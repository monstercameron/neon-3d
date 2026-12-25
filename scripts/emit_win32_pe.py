#!/usr/bin/env python3
"""
Pure-zerolang Bare-Metal Windows 11 ARM64 PE32+ (.exe + .hex) Emitter for NEON-3D.

ZERO C compiler. ZERO Clang. ZERO LLVM. ZERO assembler. ZERO linker. ZERO CRT. ZERO libc.

Emits a complete, standalone, directly-executable Windows 11 ARM64 PE32+ binary
(Machine = 0xAA64) and its corresponding `.hex` file directly from Python:
  - src/aarch64/neon3d_n1x_pe.hex   (pure machine-code hex dump)
  - build/neon3d_n1x.exe            (standalone ~112 KiB Windows ARM64 PE32+ executable)

Architecture:
  - Section 1 (.text, RX, RVA 0x1000):
      * 0x10B0..~0x1A600: Complete NEON-3D N1X AArch64 engine (TBDR, PBR, TAA, GTAO,
        5-stage Bloom, CAS, Jolt Physics, Skeletal Skinning, 24-reg Lua JIT, 16-voice
        Hybrid Polyphonic Audio Engine) with ONLY the 2 OS-privileged boundaries hooked:
          1. svc #0         -> stp x29, x30, [sp, #-16]!; bl win32_svc_tramp; ldp ...
          2. dc cvau/ic ivau -> nop, and isb (ljc_flush) -> svc #900 (FlushInstructionCache)
      * ~0x1A600..end: Pure-emitted AArch64 Win32 PE Runtime:
          - pe_entry (Per-Monitor V2 DPI, QPC init, GetCommandLineA -> Linux stack, _start)
          - win32_svc_tramp (800B full-register + FPCR + x18 TEB preservation trampoline)
          - win32_syscall_dispatch (file I/O, VirtualAlloc, WaitOnAddress futex, QPC clock,
            cluster affinity pinning, CreateThread workers, Wayland-wire -> Win32 bridge)
          - win32_wndproc (Per-Monitor V2 DPI, edge-to-edge StretchDIBits, WM_SIZE/WM_DPICHANGED,
            256B O(1) vk_to_evdev table, Raw Input 360-deg mouse look)
          - win32_audio_thread (48 kHz 16-bit stereo waveOut + 14-clip WAV bank loader calling
            bare-metal AArch64 audio_mix_block directly)
  - Section 2 (.data, RW, RVA aligned after .text):
      * Static PE32+ Import Table (KERNEL32, API-MS-WIN-CORE-SYNCH-L1-2-0, USER32, GDI32,
        DWMAPI, WINMM) resolved directly by the Windows kernel loader at image load time
      * Static strings, 256-byte vk_to_evdev LUT, WAV audio bank table
      * Zero-cost BSS tail (VirtualSize > SizeOfRawData) for runtime state & buffers
"""
import os
import struct
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS_DIR = os.path.join(REPO_ROOT, "scripts")
BUILD_DIR = os.path.join(REPO_ROOT, "build")
HEX_DIR = os.path.join(REPO_ROOT, "src", "aarch64")

TARGET = os.environ.get("NEON3D_TARGET", "n1x").lower()
for _i, _a in enumerate(sys.argv[1:], 1):
    if _a == "--target" and _i + 1 < len(sys.argv):
        TARGET = sys.argv[_i + 1].lower()
    elif _a.startswith("--target="):
        TARGET = _a.split("=", 1)[1].lower()
os.environ["NEON3D_TARGET"] = TARGET

os.makedirs(BUILD_DIR, exist_ok=True)
os.makedirs(HEX_DIR, exist_ok=True)
sys.path.insert(0, SCRIPTS_DIR)

# ---------------------------------------------------------------------------
# PE32+ Import Directory Definition (6 standard Windows 11 ARM64 DLLs)
# ---------------------------------------------------------------------------
IMPORTS = [
    ("KERNEL32.dll", [
        "VirtualAlloc",
        "CreateFileA",
        "ReadFile",
        "SetFilePointerEx",
        "WriteFile",
        "CloseHandle",
        "CreateThread",
        "ExitProcess",
        "QueryPerformanceCounter",
        "QueryPerformanceFrequency",
        "SetThreadAffinityMask",
        "SetThreadPriority",
        "GetProcessAffinityMask",
        "GetCurrentProcess",
        "GetCurrentThread",
        "FlushInstructionCache",
        "GetStdHandle",
        "GetCommandLineA",
        "Sleep",
        "GetTickCount",
        "GetModuleHandleA",
        "CreateEventA",
        "SetEvent",
        "WaitForSingleObject",
        "AddVectoredExceptionHandler",
    ]),
    ("API-MS-WIN-CORE-SYNCH-L1-2-0.dll", [
        "WaitOnAddress",
        "WakeByAddressSingle",
        "WakeByAddressAll",
    ]),
    ("USER32.dll", [
        "SetProcessDpiAwarenessContext",
        "GetDpiForSystem",
        "AdjustWindowRectExForDpi",
        "RegisterClassA",
        "CreateWindowExA",
        "ShowWindow",
        "UpdateWindow",
        "PeekMessageA",
        "TranslateMessage",
        "DispatchMessageA",
        "DefWindowProcA",
        "GetDC",
        "ReleaseDC",
        "BeginPaint",
        "EndPaint",
        "GetClientRect",
        "SetWindowTextA",
        "SetWindowPos",
        "ClipCursor",
        "ShowCursor",
        "ClientToScreen",
        "GetForegroundWindow",
        "LoadCursorA",
        "RegisterRawInputDevices",
        "GetRawInputData",
        "InvalidateRect",
        "SetForegroundWindow",
    ]),
    ("GDI32.dll", [
        "SetStretchBltMode",
        "StretchDIBits",
    ]),
    ("DWMAPI.dll", [
        "DwmFlush",
    ]),
    ("WINMM.dll", [
        "waveOutOpen",
        "waveOutPrepareHeader",
        "waveOutWrite",
        "waveOutUnprepareHeader",
        "waveOutReset",
        "waveOutClose",
    ]),
]

# 256-byte Windows Virtual-Key -> Linux evdev keycode LUT (O(1) single LDRB!)
VK_TO_EVDEV = bytearray(256)
_vk_map = {
    0x1B: 1,   # VK_ESCAPE
    ord('1'): 2, ord('2'): 3, ord('3'): 4, ord('4'): 5, ord('5'): 6, ord('6'): 7,
    0xBD: 12,  # VK_OEM_MINUS
    0xBB: 13,  # VK_OEM_PLUS
    0x08: 14,  # VK_BACK
    ord('Q'): 16, ord('W'): 17, ord('E'): 18, ord('R'): 19, ord('T'): 20,
    ord('O'): 24,
    0xDB: 26,  # [
    0xDD: 27,  # ]
    0x11: 29, 0xA2: 29, 0xA3: 29,  # CTRL
    ord('A'): 30, ord('S'): 31, ord('D'): 32, ord('F'): 33, ord('G'): 34,
    ord('L'): 38,
    0x10: 42, 0xA0: 42, 0xA1: 42,  # SHIFT
    ord('X'): 45, ord('C'): 46, ord('V'): 47, ord('B'): 48, ord('N'): 49,
    0xBC: 51,  # ,
    0xBE: 52,  # .
    0x20: 57,  # SPACE
    0x74: 63,  # F5
    0x26: 103, # UP
    0x25: 105, # LEFT
    0x27: 106, # RIGHT
    0x28: 108, # DOWN
}
for _vk, _ev in _vk_map.items():
    VK_TO_EVDEV[_vk] = _ev

# Audio bank table: (slot, loop, gain_f32, path_bytes)
from emit_audio_engine import AUDIO_BANK


class DataSectionBuilder:
    """Builds the PE32+ .data section: IAT + Import Directory + rodata + zero-cost BSS."""
    def __init__(self, base_rva):
        self.base_rva = base_rva
        self.raw = bytearray()
        self.syms = {}       # name -> RVA
        self.iat_syms = {}   # fn_name -> RVA of IAT qword
        self.idt_rva = 0
        self.idt_size = 0
        self.iat_rva = 0
        self.iat_size = 0
        self.bss_cur = 0     # offset from base_rva once frozen

    def _align_raw(self, n):
        rem = len(self.raw) % n
        if rem:
            self.raw.extend(b"\x00" * (n - rem))

    def build_imports(self):
        self._align_raw(8)
        self.iat_rva = self.base_rva + len(self.raw)
        iat_offsets = {}
        for dll, fns in IMPORTS:
            iat_offsets[dll] = len(self.raw)
            for fn in fns:
                self.iat_syms[fn] = self.base_rva + len(self.raw)
                self.raw.extend(b"\x00" * 8)
            self.raw.extend(b"\x00" * 8)  # NULL terminator
        self.iat_size = (self.base_rva + len(self.raw)) - self.iat_rva

        self._align_raw(8)
        self.idt_rva = self.base_rva + len(self.raw)
        idt_off = len(self.raw)
        num_dlls = len(IMPORTS)
        self.idt_size = (num_dlls + 1) * 20
        self.raw.extend(b"\x00" * self.idt_size)

        self._align_raw(8)
        ilt_offsets = {}
        for dll, fns in IMPORTS:
            ilt_offsets[dll] = len(self.raw)
            self.raw.extend(b"\x00" * ((len(fns) + 1) * 8))

        # Hint/Name entries & DLL names
        for idx, (dll, fns) in enumerate(IMPORTS):
            self._align_raw(2)
            dll_rva = self.base_rva + len(self.raw)
            self.raw.extend(dll.encode("ascii") + b"\x00")
            for fi, fn in enumerate(fns):
                self._align_raw(2)
                hn_rva = self.base_rva + len(self.raw)
                self.raw.extend(struct.pack("<H", 0))
                self.raw.extend(fn.encode("ascii") + b"\x00")
                struct.pack_into("<Q", self.raw, iat_offsets[dll] + fi * 8, hn_rva)
                struct.pack_into("<Q", self.raw, ilt_offsets[dll] + fi * 8, hn_rva)
            struct.pack_into(
                "<5I", self.raw, idt_off + idx * 20,
                self.base_rva + ilt_offsets[dll],
                0, 0,
                dll_rva,
                self.base_rva + iat_offsets[dll],
            )

    def add_bytes(self, name, data, align=4):
        self._align_raw(align)
        rva = self.base_rva + len(self.raw)
        self.syms[name] = rva
        self.raw.extend(data)
        return rva

    def add_cstr(self, name, s):
        if isinstance(s, str):
            s = s.encode("ascii")
        return self.add_bytes(name, s + b"\x00", align=4)

    def freeze_raw_and_start_bss(self):
        self._align_raw(16)
        self.raw_size = len(self.raw)
        self.bss_cur = self.raw_size

    def add_bss(self, name, size, align=16):
        rem = self.bss_cur % align
        if rem:
            self.bss_cur += (align - rem)
        rva = self.base_rva + self.bss_cur
        self.syms[name] = rva
        self.bss_cur += size
        return rva


# ---------------------------------------------------------------------------
# Emit Pure-AArch64 Win32 PE Runtime into A64HexBuilder `b`
# ---------------------------------------------------------------------------
def emit_win32_pe_runtime(b, ns):
    """
    Appends the complete pure-AArch64 Windows 11 ARM64 PE32+ runtime right after
    the NEON-3D engine in .text. Uses ZERO C code and NEVER touches x18 inside
    any Windows-side code path.
    """
    ARENA_BYTES   = ns["ARENA_BYTES"]
    OFF_WPOOL     = ns["OFF_WPOOL"]
    OFF_STATE     = ns["OFF_STATE"]
    ST_WIN_W      = ns["ST_WIN_W"]
    ST_WIN_H      = ns["ST_WIN_H"]
    ST_FPS_ON     = ns["ST_FPS_ON"]
    OFF_AUDIO_CLIPS    = 0x5C820000
    OFF_AUDIO_PCM_HEAP = 0x5C830000
    AUDIO_PCM_HEAP_MAX = 32 * 1024 * 1024

    # Extra fixup kinds supported by our PE finalize pass:
    #   ("adrp_data", sym) -> adrp rd, page(data_rva)
    #   ("add_data",  sym) -> add  rd, rn, lo12(data_rva)
    #   ("ldr_iat",   fn)  -> ldr  rt, [rn, lo12(iat_rva)] (64-bit)
    #   ("adrp_iat",  fn)  -> adrp rd, page(iat_rva)
    def adrp_data(rd, sym):
        b.emit(0x90000000 | rd, f"adrp x{rd}, {sym}", ("adrp_data", sym))

    def add_data_lo12(rd, rn, sym):
        b.emit(0x91000000 | (rn << 5) | rd, f"add x{rd}, x{rn}, :lo12:{sym}", ("add_data", sym))

    def lea_data(rd, sym):
        adrp_data(rd, sym)
        add_data_lo12(rd, rd, sym)

    def call_iat(fn):
        b.emit(0x90000000 | 16, f"adrp x16, __imp_{fn}", ("adrp_iat", fn))
        b.emit(0xF9400000 | (16 << 5) | 16, f"ldr x16, [x16, :lo12:__imp_{fn}]", ("ldr_iat", fn))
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

    b.stp = stp_off
    b.ldp = ldp_off

    def stp_q_off(qt1, qt2, rn, off):
        assert off % 16 == 0 and -1024 <= off <= 1008
        imm7 = (off // 16) & 0x7F
        b.emit(0xAD000000 | (imm7 << 15) | (qt2 << 10) | (rn << 5) | qt1, f"stp q{qt1}, q{qt2}, [x{rn}, #{off}]")

    def ldp_q_off(qt1, qt2, rn, off):
        assert off % 16 == 0 and -1024 <= off <= 1008
        imm7 = (off // 16) & 0x7F
        b.emit(0xAD400000 | (imm7 << 15) | (qt2 << 10) | (rn << 5) | qt1, f"ldp q{qt1}, q{qt2}, [x{rn}, #{off}]")

    def stp_d_off(dt1, dt2, rn, off):
        assert off % 8 == 0 and -512 <= off <= 504
        imm7 = (off // 8) & 0x7F
        b.emit(0x6D000000 | (imm7 << 15) | (dt2 << 10) | (rn << 5) | dt1, f"stp d{dt1}, d{dt2}, [x{rn}, #{off}]")

    def ldp_d_off(dt1, dt2, rn, off):
        assert off % 8 == 0 and -512 <= off <= 504
        imm7 = (off // 8) & 0x7F
        b.emit(0x6D400000 | (imm7 << 15) | (dt2 << 10) | (rn << 5) | dt1, f"ldp d{dt1}, d{dt2}, [x{rn}, #{off}]")

    def ldr_x_lsl3(rt, rn, rm):
        b.emit(0xF8607800 | (rm << 16) | (rn << 5) | rt, f"ldr x{rt}, [x{rn}, x{rm}, lsl #3]")

    def str_x_lsl3(rt, rn, rm):
        b.emit(0xF8207800 | (rm << 16) | (rn << 5) | rt, f"str x{rt}, [x{rn}, x{rm}, lsl #3]")

    def ldrb_reg(wt, rn, rm):
        b.emit(0x38606800 | (rm << 16) | (rn << 5) | wt, f"ldrb w{wt}, [x{rn}, x{rm}]")

    def strb_reg(wt, rn, rm):
        b.emit(0x38206800 | (rm << 16) | (rn << 5) | wt, f"strb w{wt}, [x{rn}, x{rm}]")

    def ldrsw_u(xt, rn, off=0):
        assert off % 4 == 0
        b.emit(0xB9800000 | ((off // 4) << 10) | (rn << 5) | xt, f"ldrsw x{xt}, [x{rn}, #{off}]")

    def udiv64(rd, rn, rm):
        b.udiv(rd, rn, rm, w=False)

    def msub64(rd, rn, rm, ra):
        b.emit(0x9B008000 | (rm << 16) | (ra << 10) | (rn << 5) | rd, f"msub x{rd}, x{rn}, x{rm}, x{ra}")

    def neg_w(wd, wn):
        b.sub_reg(wd, 31, wn, w=True)

    # =========================================================================
    # 1. pe_entry: Windows ARM64 PE32+ Entry Point (ZERO C / ZERO CRT!)
    # =========================================================================
    b.align(16)
    b.label("pe_entry")
    b.sub_imm(31, 31, 64)
    b.stp(29, 30, 31, 48)

    # Save genuine main-thread Windows TEB (x18) into g_teb_table[0] & record PE image base
    lea_data(9, "g_teb_table")
    b.str_u(18, 9, 0)
    b.movz(0, 0); call_iat("GetModuleHandleA")
    store_g64(0, "g_image_base")

    # Install pure-AArch64 Vectored Exception Handler -> writes build\pe_crash.log on any fatal crash!
    b.movz(0, 1, w=True)
    b.adr(1, "win32_veh_handler")
    call_iat("AddVectoredExceptionHandler")

    # Enable True Per-Monitor V2 DPI Awareness BEFORE any window or GDI call!
    # SetProcessDpiAwarenessContext((HANDLE)-4)
    b.movn(0, 3)  # x0 = -4
    call_iat("SetProcessDpiAwarenessContext")

    # QueryPerformanceFrequency(&g_qpc_freq)
    lea_data(0, "g_qpc_freq")
    call_iat("QueryPerformanceFrequency")
    load_g64(0, "g_qpc_freq")
    b.cbnz(0, "pe_qpc_ok")
    b.movz(0, 1); store_g64(0, "g_qpc_freq")
    b.label("pe_qpc_ok")

    # Initialize g_fds[0..255] = INVALID_HANDLE_VALUE (-1)
    lea_data(0, "g_fds")
    b.movn(1, 0)
    b.movz(2, 256)
    b.label("pe_fd_init")
    b.str_u(1, 0, 0); b.add_imm(0, 0, 8)
    b.sub_imm(2, 2, 1); b.cbnz(2, "pe_fd_init")

    # Initialize g_serial = 1
    b.movz(0, 1, w=True); store_g32(0, "g_serial")

    # Parse GetCommandLineA() into g_cmdline_buf + Linux initial stack g_linux_stack!
    # Format expected by _start: [sp+0]=argc, [sp+8]=argv[0], ..., [sp+8*(argc+1)]=NULL
    call_iat("GetCommandLineA")
    # x19 = src ptr, x20 = dst ptr (g_cmdline_buf), x21 = argv array (&g_linux_stack[1]), x22 = argc
    b.mov(19, 0)
    lea_data(20, "g_cmdline_buf")
    lea_data(21, "g_linux_stack")
    b.add_imm(21, 21, 8)
    b.movz(22, 0)

    b.label("cmd_skip_ws")
    b.ldrb_u(0, 19, 0)
    b.cbz(0, "cmd_done", w=True)
    b.cmp_imm(0, 32, w=True); b.bcc("eq", "cmd_ws_adv")
    b.cmp_imm(0, 9, w=True);  b.bcc("ne", "cmd_tok_start")
    b.label("cmd_ws_adv")
    b.add_imm(19, 19, 1); b.b("cmd_skip_ws")

    b.label("cmd_tok_start")
    b.cmp_imm(22, 250); b.bcc("hs", "cmd_done")
    # Record argv[argc] = x20
    b.str_u(20, 21, 0)
    b.add_imm(21, 21, 8)
    b.add_imm(22, 22, 1)
    # w23 = in_quote (0 or 1)
    b.movz(23, 0, w=True)

    b.label("cmd_tok_lp")
    b.ldrb_u(0, 19, 0)
    b.cbz(0, "cmd_tok_end", w=True)
    b.cmp_imm(0, 34, w=True); b.bcc("ne", "cmd_not_q") # '"'
    b.movz(1, 1, w=True); b.eor_reg(23, 23, 1, w=True)
    b.add_imm(19, 19, 1); b.b("cmd_tok_lp")
    b.label("cmd_not_q")
    b.cbnz(23, "cmd_store_ch", w=True)
    b.cmp_imm(0, 32, w=True); b.bcc("eq", "cmd_tok_end")
    b.cmp_imm(0, 9, w=True);  b.bcc("eq", "cmd_tok_end")
    b.label("cmd_store_ch")
    b.strb_u(0, 20, 0); b.add_imm(20, 20, 1); b.add_imm(19, 19, 1)
    b.b("cmd_tok_lp")

    b.label("cmd_tok_end")
    b.strb_u(31, 20, 0); b.add_imm(20, 20, 1)
    b.b("cmd_skip_ws")

    b.label("cmd_done")
    # NULL-terminate argv and store argc at g_linux_stack[0]
    b.str_u(31, 21, 0)
    lea_data(9, "g_linux_stack")
    b.str_u(22, 9, 0)

    # Copy Linux stack frame onto our 4 MiB pre-committed main OS stack (16B aligned)
    # so the engine has the full 4 MiB stack below SP!
    # Reserve 2048 bytes on main stack for [argc, argv..., NULL]
    b.sub_imm(31, 31, 2048)
    b.add_imm(0, 31, 0)   # dst = sp
    lea_data(1, "g_linux_stack")
    b.add_imm(2, 22, 2)   # count = argc + 2 qwords
    b.label("cmd_cp_lp")
    b.ldr_u(3, 1, 0); b.str_u(3, 0, 0)
    b.add_imm(1, 1, 8); b.add_imm(0, 0, 8)
    b.sub_imm(2, 2, 1); b.cbnz(2, "cmd_cp_lp")

    # Jump straight into bare-metal NEON-3D _start!
    b.b("_start")

    # =========================================================================
    # 1B. win32_veh_handler(x0 = EXCEPTION_POINTERS*) -> 0 (EXCEPTION_CONTINUE_SEARCH)
    #     Writes exact faulting Code, PC, RVA, LR, SP, X18, FaultAddr to build\pe_crash.log
    # =========================================================================
    b.align(16)
    b.label("win32_veh_handler")
    b.stp_pre(29, 30, 31, -16)
    b.stp_pre(19, 20, 31, -16)
    b.stp_pre(21, 22, 31, -16)
    b.stp_pre(23, 24, 31, -16)
    b.sub_imm(31, 31, 256) # [sp+0]=written(4B), [sp+16..247]=crash text buffer

    b.ldr_u(19, 0, 0)  # ExceptionRecord*
    b.ldr_u(20, 0, 8)  # ContextRecord*
    b.ldr_u(21, 19, 0, w=True) # ExceptionCode
    # Only log genuine fatal crashes (any NTSTATUS 0xCxxxxxxx fatal exception, e.g. AV, ILL, STK, ALIGN, DIV0, FASTFAIL)
    b.lsr_imm(1, 21, 28, w=True); b.cmp_imm(1, 0xC, w=True); b.bcc("eq", "veh_log")
    b.b("veh_ret")

    b.label("veh_log")
    b.add_imm(22, 31, 16) # x22 = cursor
    # Helper inline macro: emit 4-char tag + 16-hex u64 + '\n'
    def _veh_emit_kv(tag4, val_reg):
        for ch in tag4:
            b.movz(1, ord(ch), w=True); b.strb_u(1, 22, 0); b.add_imm(22, 22, 1)
        b.mov(23, val_reg)
        b.movz(24, 16, w=True)
        lbl = f"veh_hx_{tag4.strip().replace('=', '')}"
        b.label(lbl)
        b.lsr_imm(1, 23, 60)
        b.lsl_imm(23, 23, 4)
        b.cmp_imm(1, 10, w=True)
        b.add_imm(2, 1, ord('0'), w=True)
        b.add_imm(3, 1, ord('A') - 10, w=True)
        b.csel(1, 2, 3, 3, w=True) # lo -> '0'+d else 'A'+d-10
        b.strb_u(1, 22, 0); b.add_imm(22, 22, 1)
        b.sub_imm(24, 24, 1, w=True); b.cbnz(24, lbl, w=True)
        b.movz(1, 10, w=True); b.strb_u(1, 22, 0); b.add_imm(22, 22, 1)

    _veh_emit_kv("COD=", 21)
    b.ldr_u(0, 20, 264); _veh_emit_kv("PC =", 0)
    load_g64(1, "g_image_base"); b.sub_reg(0, 0, 1); _veh_emit_kv("RVA=", 0)
    b.ldr_u(0, 20, 248); _veh_emit_kv("LR =", 0)
    b.ldr_u(0, 20, 256); _veh_emit_kv("SP =", 0)
    b.ldr_u(0, 20, 152); _veh_emit_kv("X18=", 0)
    b.ldr_u(0, 19, 40);  _veh_emit_kv("ADR=", 0)

    # CreateFileA("build\\pe_crash.log", GENERIC_WRITE, FILE_SHARE_READ, 0, CREATE_ALWAYS=2, 0x80, 0)
    lea_data(0, "s_crash_log")
    b.mov_imm32(1, 0x40000000)
    b.movz(2, 1, w=True); b.movz(3, 0); b.movz(4, 2, w=True); b.movz(5, 0x80, w=True); b.movz(6, 0)
    call_iat("CreateFileA")
    b.movn(1, 0); b.cmp_reg(0, 1); b.bcc("eq", "veh_ret")
    b.mov(23, 0)
    b.add_imm(1, 31, 16)
    b.sub_reg(2, 22, 1, w=True)
    b.add_imm(3, 31, 0); b.movz(4, 0)
    call_iat("WriteFile")
    b.mov(0, 23); call_iat("CloseHandle")

    b.label("veh_ret")
    b.add_imm(31, 31, 256)
    b.ldp_post(23, 24, 31, 16)
    b.ldp_post(21, 22, 31, 16)
    b.ldp_post(19, 20, 31, 16)
    b.ldp_post(29, 30, 31, 16)
    b.movz(0, 0) # EXCEPTION_CONTINUE_SEARCH
    b.ret()

    # =========================================================================
    # 2. win32_svc_tramp: Full-Register + FPCR Syscall Trampoline (x18 TEB untouched!)
    #    Called via: stp x29, x30, [sp, #-16]!; bl win32_svc_tramp; ldp ...
    # =========================================================================
    b.align(16)
    b.label("win32_svc_tramp")
    # Allocate Win32RegFrame (0x320 = 800 bytes)
    #   0x000..0x0FF: x[0..31] (x[30]=ret_pc, x[31]=caller_sp)
    #   0x100..0x2FF: q[0..31]
    #   0x300:        saved FPCR
    b.sub_imm(31, 31, 0x320)
    for pair in range(0, 16, 2):
        b.stp(pair, pair + 1, 31, pair * 8)
    for pair in range(16, 28, 2):
        b.stp(pair, pair + 1, 31, pair * 8)
    b.str_u(28, 31, 28 * 8)
    # Original x29 was pushed at [sp + 0x320] before bl win32_svc_tramp
    b.ldr_u(16, 31, 0x320)
    b.str_u(16, 31, 29 * 8)
    b.str_u(30, 31, 30 * 8)
    b.add_imm(16, 31, 0x330)
    b.str_u(16, 31, 31 * 8)

    for qp in range(0, 32, 2):
        stp_q_off(qp, qp + 1, 31, 0x100 + qp * 16)

    b.mrs_fpcr(9)
    b.str_u(9, 31, 0x300)

    # Call pure-AArch64 win32_syscall_dispatch(x0 = frame) — x18 is ALWAYS genuine Windows TEB!
    b.add_imm(0, 31, 0)
    b.add_imm(29, 31, 0)
    b.bl("win32_syscall_dispatch")

    # Restore engine FPCR, q0..q31, x0..x17, x19..x30 (NEVER overwrite x18 TEB!)
    b.ldr_u(9, 31, 0x300)
    b.msr_fpcr(9)
    for qp in range(0, 32, 2):
        ldp_q_off(qp, qp + 1, 31, 0x100 + qp * 16)
    b.ldr_u(30, 31, 30 * 8)
    b.ldr_u(28, 31, 28 * 8)
    for pair in range(26, 19, -2):
        b.ldp(pair, pair + 1, 31, pair * 8)
    b.ldr_u(19, 31, 19 * 8)
    b.ldp(16, 17, 31, 16 * 8)
    for pair in range(14, -1, -2):
        b.ldp(pair, pair + 1, 31, pair * 8)
    b.add_imm(31, 31, 0x320)
    b.ret()

    # =========================================================================
    # 3. win32_worker_entry(x0 = &g_worker_args[tid])
    #    WorkerArgs layout (288 bytes):
    #      +0x000: child_sp (u64)
    #      +0x008: tid (u64)
    #      +0x010: regs[32] (256 bytes, copy of Win32RegFrame.x[0..31])
    # =========================================================================
    b.align(16)
    b.label("win32_worker_entry")
    b.ldr_u(1, 0, 0x08)       # x1 = tid
    b.cmp_imm(1, 32); b.bcc("hs", "we_no_teb")
    lea_data(2, "g_teb_table")
    str_x_lsl3(18, 2, 1)      # g_teb_table[tid] = genuine worker TEB!
    b.label("we_no_teb")
    b.ldr_u(2, 0, 0x00)       # x2 = child_sp (inside dedicated OFF_WSTACK + (tid<<16) + 0xFFE0, disjoint from OFF_WPOOL!)
    # Update Windows TEB.StackBase ([x18+0x08]) & TEB.StackLimit ([x18+0x10]) for the dedicated 64 KiB worker stack!
    b.add_imm(3, 2, 0x20)
    b.mov_imm32(4, 0xF000)
    b.sub_reg(4, 2, 4)
    b.str_u(3, 18, 0x08)      # TEB.NtTib.StackBase  = dedicated stack top (+0x10000)
    b.str_u(4, 18, 0x10)      # TEB.NtTib.StackLimit = dedicated stack bottom (60 KiB stack, 0 overlap with staging/TRI_CACHE!)
    b.add_imm(31, 2, 0)       # sp = child_sp
    b.add_imm(17, 0, 0x10)    # x17 = &regs[0]
    b.ldp(19, 20, 17, 19 * 8)
    b.ldp(21, 22, 17, 21 * 8)
    b.ldp(23, 24, 17, 23 * 8)
    b.ldp(25, 26, 17, 25 * 8)
    b.ldp(27, 28, 17, 27 * 8)
    b.movz(0, 0)
    b.b("worker_entry")

    # =========================================================================
    # 4. Outbound Synthetic Wayland Event Ring Helpers
    #    rx_append(x0=src, x1=len), rx_u32(w0=val)
    # =========================================================================
    b.align(16)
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

    # queue_wl_global(w0=name, x1=iface_cstr, w2=ver)
    b.label("queue_wl_global")
    b.stp_pre(29, 30, 31, -16)
    b.stp_pre(19, 20, 31, -16)
    b.stp_pre(21, 22, 31, -16)
    b.mov(19, 0, w=True)   # w19 = name
    b.mov(20, 1)           # x20 = iface ptr
    b.mov(21, 2, w=True)   # w21 = ver
    # strlen(x20) + 1 -> w22
    b.movz(22, 0, w=True)
    b.label("qwg_sl")
    ldrb_reg(3, 20, 22)
    b.add_imm(22, 22, 1, w=True)
    b.cbnz(3, "qwg_sl", w=True)
    # pad = (slen + 3) & ~3
    b.add_imm(4, 22, 3, w=True); b.lsr_imm(4, 4, 2, w=True); b.lsl_imm(4, 4, 2, w=True)
    b.sub_imm(31, 31, 16); b.str_u(4, 31, 0, w=True)
    b.movz(0, 2, w=True); b.bl("rx_u32")         # wl_registry = 2
    b.ldr_u(4, 31, 0, w=True); b.add_imm(0, 4, 20, w=True); b.lsl_imm(0, 0, 16, w=True)
    b.bl("rx_u32")                                # (msg_len << 16) | 0
    b.mov(0, 19, w=True); b.bl("rx_u32")          # name
    b.mov(0, 22, w=True); b.bl("rx_u32")          # slen
    b.mov(0, 20); b.mov(1, 22, w=True); b.bl("rx_append")
    # zero padding bytes (pad - slen)
    b.ldr_u(4, 31, 0, w=True); b.sub_reg(1, 4, 22, w=True)
    b.cbz(1, "qwg_nopad", w=True)
    lea_data(0, "s_zeros")
    b.bl("rx_append")
    b.label("qwg_nopad")
    b.mov(0, 21, w=True); b.bl("rx_u32")          # ver
    b.add_imm(31, 31, 16)
    b.ldp_post(21, 22, 31, 16)
    b.ldp_post(19, 20, 31, 16)
    b.ldp_post(29, 30, 31, 16)
    b.ret()

    # queue_wl_callback_done(w0=cb_id)
    b.label("queue_wl_callback_done")
    b.stp_pre(29, 30, 31, -16)
    b.stp_pre(19, 20, 31, -16)
    b.mov(19, 0, w=True)
    b.bl("rx_u32")
    b.mov_imm32(0, (12 << 16) | 0); b.bl("rx_u32")
    call_iat("GetTickCount")
    b.bl("rx_u32")
    b.ldp_post(19, 20, 31, 16)
    b.ldp_post(29, 30, 31, 16)
    b.ret()

    # queue_xdg_configure(w0=w, w1=h)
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
    load_g32(0, "g_serial")
    b.add_imm(1, 0, 1, w=True); store_g32(1, "g_serial")
    b.bl("rx_u32")
    b.ldp_post(19, 20, 31, 16)
    b.ldp_post(29, 30, 31, 16)
    b.ret()

    # queue_xdg_close()
    b.label("queue_xdg_close")
    b.stp_pre(29, 30, 31, -16)
    b.movz(0, 14, w=True); b.bl("rx_u32")
    b.mov_imm32(0, (8 << 16) | 1); b.bl("rx_u32")
    b.ldp_post(29, 30, 31, 16)
    b.ret()

    # queue_wl_key(w0=evdev, w1=state)
    b.label("queue_wl_key")
    b.stp_pre(29, 30, 31, -16)
    b.stp_pre(19, 20, 31, -16)
    b.mov(19, 0, w=True); b.mov(20, 1, w=True)
    b.movz(0, 17, w=True); b.bl("rx_u32")
    b.mov_imm32(0, (24 << 16) | 3); b.bl("rx_u32")
    load_g32(0, "g_serial"); b.add_imm(1, 0, 1, w=True); store_g32(1, "g_serial")
    b.bl("rx_u32")
    call_iat("GetTickCount"); b.bl("rx_u32")
    b.mov(0, 19, w=True); b.bl("rx_u32")
    b.mov(0, 20, w=True); b.bl("rx_u32")
    b.ldp_post(19, 20, 31, 16)
    b.ldp_post(29, 30, 31, 16)
    b.ret()

    # queue_wl_kbd_leave()
    b.label("queue_wl_kbd_leave")
    b.stp_pre(29, 30, 31, -16)
    b.movz(0, 17, w=True); b.bl("rx_u32")
    b.mov_imm32(0, (12 << 16) | 2); b.bl("rx_u32")
    load_g32(0, "g_serial"); b.add_imm(1, 0, 1, w=True); store_g32(1, "g_serial")
    b.bl("rx_u32")
    b.ldp_post(29, 30, 31, 16)
    b.ret()

    # queue_wl_button(w0=btn, w1=state)
    b.label("queue_wl_button")
    b.stp_pre(29, 30, 31, -16)
    b.stp_pre(19, 20, 31, -16)
    b.mov(19, 0, w=True); b.mov(20, 1, w=True)
    b.movz(0, 18, w=True); b.bl("rx_u32")
    b.mov_imm32(0, (24 << 16) | 3); b.bl("rx_u32")
    load_g32(0, "g_serial"); b.add_imm(1, 0, 1, w=True); store_g32(1, "g_serial")
    b.bl("rx_u32")
    call_iat("GetTickCount"); b.bl("rx_u32")
    b.mov(0, 19, w=True); b.bl("rx_u32")
    b.mov(0, 20, w=True); b.bl("rx_u32")
    b.ldp_post(19, 20, 31, 16)
    b.ldp_post(29, 30, 31, 16)
    b.ret()

    # queue_wl_rel_motion(w0=dx, w1=dy)
    b.label("queue_wl_rel_motion")
    b.stp_pre(29, 30, 31, -16)
    b.stp_pre(19, 20, 31, -16)
    b.lsl_imm(19, 0, 8, w=True); b.lsl_imm(20, 1, 8, w=True) # 24.8 fixed
    b.movz(0, 20, w=True); b.bl("rx_u32")
    b.mov_imm32(0, (32 << 16) | 0); b.bl("rx_u32")
    b.movz(0, 0, w=True); b.bl("rx_u32")
    call_iat("GetTickCount"); b.bl("rx_u32")
    b.mov(0, 19, w=True); b.bl("rx_u32")
    b.mov(0, 20, w=True); b.bl("rx_u32")
    b.mov(0, 19, w=True); b.bl("rx_u32")
    b.mov(0, 20, w=True); b.bl("rx_u32")
    b.ldp_post(19, 20, 31, 16)
    b.ldp_post(29, 30, 31, 16)
    b.ret()

    # =========================================================================
    # 5. Mouse Lock / Clip + Edge-to-Edge StretchDIBits Presenter
    # =========================================================================
    b.label("update_mouse_clip")
    b.stp_pre(29, 30, 31, -16)
    b.sub_imm(31, 31, 32) # [sp+0]=RECT (16B)
    load_g32(0, "g_mouse_locked"); b.cbz(0, "umc_done", w=True)
    load_g64(0, "g_hwnd"); b.cbz(0, "umc_done")
    b.add_imm(1, 31, 0); call_iat("GetClientRect")
    load_g64(0, "g_hwnd"); b.add_imm(1, 31, 0); call_iat("ClientToScreen")
    load_g64(0, "g_hwnd"); b.add_imm(1, 31, 8); call_iat("ClientToScreen")
    b.add_imm(0, 31, 0); call_iat("ClipCursor")
    b.label("umc_done")
    b.add_imm(31, 31, 32)
    b.ldp_post(29, 30, 31, 16)
    b.ret()

    # set_mouse_lock(w0 = 0 or 1)
    b.label("set_mouse_lock")
    b.stp_pre(29, 30, 31, -16)
    b.stp_pre(19, 20, 31, -16)
    b.mov(19, 0, w=True)
    load_g32(1, "g_mouse_locked")
    b.cmp_reg(19, 1, w=True); b.bcc("eq", "sml_done")
    store_g32(19, "g_mouse_locked")
    b.cbz(19, "sml_unlock", w=True)
    load_g64(0, "g_hwnd"); b.cbz(0, "sml_done")
    b.bl("update_mouse_clip")
    b.label("sml_hide")
    b.movz(0, 0, w=True); call_iat("ShowCursor")
    b.cmp_imm(0, 0, w=True); b.bcc("ge", "sml_hide")
    b.b("sml_done")
    b.label("sml_unlock")
    b.movz(0, 0); call_iat("ClipCursor")
    b.label("sml_show")
    b.movz(0, 1, w=True); call_iat("ShowCursor")
    b.cmp_imm(0, 0, w=True); b.bcc("lt", "sml_show")
    b.label("sml_done")
    b.ldp_post(19, 20, 31, 16)
    b.ldp_post(29, 30, 31, 16)
    b.ret()

    # win32_present_to_dc(x0=hdc, w1=buf_id)
    # ALWAYS fills 100% of GetClientRect (0..dst_w, 0..dst_h) with zero flicker/mismatch!
    b.label("win32_present_to_dc")
    b.stp_pre(29, 30, 31, -16)
    b.stp_pre(19, 20, 31, -16)
    b.stp_pre(21, 22, 31, -16)
    b.stp_pre(23, 24, 31, -16)
    b.sub_imm(31, 31, 112) # [sp+0..39]=StretchDIBits stack args (5x8), [sp+48..87]=BMI(40B), [sp+96..111]=RECT(16B)

    b.mov(19, 0)          # x19 = hdc
    b.mov(20, 1, w=True)  # w20 = buf_id
    b.cbz(19, "ptd_done")
    load_g64(21, "g_hwnd");     b.cbz(21, "ptd_done")
    load_g64(22, "g_shm_base"); b.cbz(22, "ptd_done")

    # Look up buf_id in g_wl_bufs[0..31] (each 20B -> 32B stride: +0 id, +4 off, +8 w, +12 h, +16 stride)
    b.cbz(20, "ptd_use_last", w=True)
    lea_data(2, "g_wl_bufs")
    b.movz(3, 32, w=True)
    b.label("ptd_find")
    b.ldr_u(4, 2, 0, w=True)
    b.cmp_reg(4, 20, w=True); b.bcc("eq", "ptd_found")
    b.add_imm(2, 2, 32)
    b.sub_imm(3, 3, 1, w=True); b.cbnz(3, "ptd_find", w=True)
    b.b("ptd_use_last")

    b.label("ptd_found")
    b.ldr_u(4, 2, 4, w=True)  # off
    b.ldr_u(5, 2, 8, w=True)  # w
    b.ldr_u(6, 2, 12, w=True) # h
    b.ldr_u(7, 2, 16, w=True) # stride
    b.cbz(5, "ptd_use_last", w=True); b.cbz(6, "ptd_use_last", w=True)
    # Bounds check: off + stride * h <= g_shm_size
    b.mul(8, 7, 6); b.add_reg(8, 8, 4)
    load_g64(9, "g_shm_size")
    b.cmp_reg(8, 9); b.bcc("hi", "ptd_use_last")
    # Save sticky last-valid framebuffer params (eliminates black flash on resize!)
    store_g32(4, "g_last_fb_off")
    store_g32(5, "g_last_fb_w")
    store_g32(6, "g_last_fb_h")
    b.b("ptd_have_fb")

    b.label("ptd_use_last")
    load_g32(4, "g_last_fb_off")
    load_g32(5, "g_last_fb_w")
    load_g32(6, "g_last_fb_h")
    b.cbz(5, "ptd_done", w=True); b.cbz(6, "ptd_done", w=True)

    b.label("ptd_have_fb")
    b.add_reg(22, 22, 4)  # x22 = lpBits = g_shm_base + off
    b.mov(23, 5, w=True)  # w23 = src_w
    b.mov(24, 6, w=True)  # w24 = src_h

    # GetClientRect(g_hwnd, sp+96)
    b.mov(0, 21); b.add_imm(1, 31, 96)
    call_iat("GetClientRect")
    b.ldr_u(0, 31, 96, w=True)   # left
    b.ldr_u(1, 31, 100, w=True)  # top
    b.ldr_u(2, 31, 104, w=True)  # right
    b.ldr_u(3, 31, 108, w=True)  # bottom
    b.sub_reg(2, 2, 0, w=True)   # dst_w
    b.sub_reg(3, 3, 1, w=True)   # dst_h
    b.cmp_imm(2, 0, w=True); b.bcc("le", "ptd_done")
    b.cmp_imm(3, 0, w=True); b.bcc("le", "ptd_done")
    # Save dst_w, dst_h in sp+40, sp+44 across SetStretchBltMode
    b.str_u(2, 31, 40, w=True); b.str_u(3, 31, 44, w=True)

    # Zero & populate BITMAPINFOHEADER at sp+48 (40 bytes)
    b.stp(31, 31, 31, 48); b.stp(31, 31, 31, 64); b.str_u(31, 31, 80)
    b.movz(4, 40, w=True); b.str_u(4, 31, 48, w=True)   # biSize = 40
    b.str_u(23, 31, 52, w=True)                          # biWidth = src_w
    neg_w(4, 24); b.str_u(4, 31, 56, w=True)             # biHeight = -src_h (top-down!)
    b.mov_imm32(4, (32 << 16) | 1); b.str_u(4, 31, 60, w=True) # biPlanes=1, biBitCount=32

    # SetStretchBltMode(hdc, COLORONCOLOR=3)
    b.mov(0, 19); b.movz(1, 3, w=True)
    call_iat("SetStretchBltMode")

    # StretchDIBits(hdc, 0, 0, dst_w, dst_h, 0, 0, src_w, src_h, lpBits, &bmi, 0, SRCCOPY)
    b.str_u(24, 31, 0)                  # [sp+0]  = SrcHeight
    b.str_u(22, 31, 8)                  # [sp+8]  = lpBits
    b.add_imm(4, 31, 48); b.str_u(4, 31, 16) # [sp+16] = &bmi
    b.str_u(31, 31, 24)                 # [sp+24] = DIB_RGB_COLORS (0)
    b.mov_imm32(4, 0x00CC0020); b.str_u(4, 31, 32) # [sp+32] = SRCCOPY
    b.mov(0, 19)                        # x0 = hdc
    b.movz(1, 0, w=True)                # x1 = 0
    b.movz(2, 0, w=True)                # x2 = 0
    b.ldr_u(3, 31, 40, w=True)          # x3 = dst_w
    b.ldr_u(4, 31, 44, w=True)          # x4 = dst_h
    b.movz(5, 0, w=True)                # x5 = 0
    b.movz(6, 0, w=True)                # x6 = 0
    b.mov(7, 23, w=True)                # x7 = src_w
    call_iat("StretchDIBits")

    b.label("ptd_done")
    b.add_imm(31, 31, 112)
    b.ldp_post(23, 24, 31, 16)
    b.ldp_post(21, 22, 31, 16)
    b.ldp_post(19, 20, 31, 16)
    b.ldp_post(29, 30, 31, 16)
    b.ret()

    # win32_present_buffer(w0 = buf_id)
    b.label("win32_present_buffer")
    b.stp_pre(29, 30, 31, -16)
    b.stp_pre(19, 20, 31, -16)
    b.mov(19, 0, w=True)
    b.cbz(19, "wpb_done", w=True)
    load_g64(20, "g_hwnd"); b.cbz(20, "wpb_done")
    store_g32(19, "g_last_buf_id")
    b.mov(0, 20); call_iat("GetDC")
    b.cbz(0, "wpb_done")
    b.sub_imm(31, 31, 16); b.str_u(0, 31, 0)
    b.mov(1, 19, w=True); b.bl("win32_present_to_dc")
    b.mov(0, 20); b.ldr_u(1, 31, 0); call_iat("ReleaseDC")
    b.add_imm(31, 31, 16)
    b.label("wpb_done")
    b.ldp_post(19, 20, 31, 16)
    b.ldp_post(29, 30, 31, 16)
    b.ret()

    # =========================================================================
    # 6. win32_wndproc(x0=hwnd, w1=msg, x2=wp, x3=lp) -> x0
    # =========================================================================
    b.align(16)
    b.label("win32_wndproc")
    b.stp_pre(29, 30, 31, -16)
    b.stp_pre(19, 20, 31, -16)
    b.stp_pre(21, 22, 31, -16)
    b.mov(19, 0); b.mov(20, 1, w=True); b.mov(21, 2); b.mov(22, 3)

    # WM_ERASEBKGND (0x0014) -> return 1
    b.cmp_imm(20, 0x0014, w=True); b.bcc("ne", "wp_c_paint")
    b.movz(0, 1); b.b("wp_ret")

    # WM_PAINT (0x000F)
    b.label("wp_c_paint")
    b.cmp_imm(20, 0x000F, w=True); b.bcc("ne", "wp_c_close")
    b.sub_imm(31, 31, 80) # PAINTSTRUCT (72B)
    b.mov(0, 19); b.add_imm(1, 31, 0); call_iat("BeginPaint")
    load_g32(1, "g_last_buf_id")
    b.bl("win32_present_to_dc")
    b.mov(0, 19); b.add_imm(1, 31, 0); call_iat("EndPaint")
    b.add_imm(31, 31, 80)
    b.movz(0, 0); b.b("wp_ret")

    # WM_CLOSE (0x0010)
    b.label("wp_c_close")
    b.cmp_imm(20, 0x0010, w=True); b.bcc("ne", "wp_c_destroy")
    b.movz(0, 0, w=True); b.bl("set_mouse_lock")
    b.movz(0, 1, w=True); store_g32(0, "g_win_closed")
    b.bl("queue_xdg_close")
    b.movz(0, 0); b.b("wp_ret")

    # WM_DESTROY (0x0002)
    b.label("wp_c_destroy")
    b.cmp_imm(20, 0x0002, w=True); b.bcc("ne", "wp_c_killfoc")
    b.movz(0, 0, w=True); b.bl("set_mouse_lock")
    b.movz(0, 1, w=True); store_g32(0, "g_win_closed")
    b.movz(0, 0); b.b("wp_ret")

    # WM_KILLFOCUS (0x0008)
    b.label("wp_c_killfoc")
    b.cmp_imm(20, 0x0008, w=True); b.bcc("ne", "wp_c_move")
    b.movz(0, 0, w=True); b.bl("set_mouse_lock")
    b.bl("queue_wl_kbd_leave")
    b.movz(0, 0); b.b("wp_ret")

    # WM_MOVE (0x0003)
    b.label("wp_c_move")
    b.cmp_imm(20, 0x0003, w=True); b.bcc("ne", "wp_c_dpi")
    b.bl("update_mouse_clip")
    b.movz(0, 0); b.b("wp_ret")

    # WM_DPICHANGED (0x02E0)
    b.label("wp_c_dpi")
    b.cmp_imm(20, 0x02E0, w=True); b.bcc("ne", "wp_c_size")
    b.cbz(22, "wp_ret0")
    b.ldr_u(2, 22, 0, w=True)   # left
    b.ldr_u(3, 22, 4, w=True)   # top
    b.ldr_u(4, 22, 8, w=True)   # right
    b.ldr_u(5, 22, 12, w=True)  # bottom
    b.sub_reg(4, 4, 2, w=True)  # w
    b.sub_reg(5, 5, 3, w=True)  # h
    b.mov(0, 19); b.movz(1, 0); b.movz(6, 0x14, w=True) # SWP_NOZORDER|SWP_NOACTIVATE
    call_iat("SetWindowPos")
    b.mov(0, 19); b.movz(1, 0); b.movz(2, 0, w=True)
    call_iat("InvalidateRect")
    b.movz(0, 0); b.b("wp_ret")

    # WM_SIZE (0x0005)
    b.label("wp_c_size")
    b.cmp_imm(20, 0x0005, w=True); b.bcc("ne", "wp_c_keydown")
    b.cmp_imm(21, 1, w=True); b.bcc("eq", "wp_ret0") # SIZE_MINIMIZED
    b.mov_imm32(4, 0xFFFF)
    b.and_reg(0, 22, 4, w=True)      # nw = LOWORD(lp)
    b.lsr_imm(1, 22, 16, w=True); b.and_reg(1, 1, 4, w=True) # nh = HIWORD(lp)
    b.cmp_imm(0, 64, w=True); b.bcc("lo", "wp_ret0")
    b.cmp_imm(1, 64, w=True); b.bcc("lo", "wp_ret0")
    store_g32(0, "g_win_w"); store_g32(1, "g_win_h")
    store_g32(0, "g_pending_cfg_w"); store_g32(1, "g_pending_cfg_h")
    b.bl("update_mouse_clip")
    b.mov(0, 19); b.movz(1, 0); b.movz(2, 0, w=True)
    call_iat("InvalidateRect")
    b.movz(0, 0); b.b("wp_ret")

    # WM_KEYDOWN (0x0100) / WM_SYSKEYDOWN (0x0104)
    b.label("wp_c_keydown")
    b.cmp_imm(20, 0x0100, w=True); b.bcc("eq", "wp_keydown")
    b.cmp_imm(20, 0x0104, w=True); b.bcc("ne", "wp_c_keyup")
    b.label("wp_keydown")
    b.cmp_imm(21, 0x09, w=True); b.bcc("eq", "wp_unlock_ret0") # VK_TAB
    b.cmp_imm(21, 0x12, w=True); b.bcc("eq", "wp_unlock_ret0") # VK_MENU
    b.cmp_imm(21, 0x1B, w=True); b.bcc("ne", "wp_kd_rep")      # VK_ESCAPE
    load_g32(0, "g_mouse_locked"); b.cbnz(0, "wp_unlock_ret0", w=True)
    b.label("wp_kd_rep")
    # Ignore auto-repeat: bit 30 of lParam
    b.lsr_imm(0, 22, 30, w=True); b.movz(1, 1, w=True); b.and_reg(0, 0, 1, w=True)
    b.cbnz(0, "wp_ret0", w=True)
    b.cmp_imm(21, 256); b.bcc("hs", "wp_ret0")
    lea_data(0, "vk_to_evdev")
    ldrb_reg(0, 0, 21)
    b.cbz(0, "wp_ret0", w=True)
    b.movz(1, 1, w=True); b.bl("queue_wl_key")
    b.movz(0, 0); b.b("wp_ret")

    b.label("wp_unlock_ret0")
    b.movz(0, 0, w=True); b.bl("set_mouse_lock")
    b.movz(0, 0); b.b("wp_ret")

    # WM_KEYUP (0x0101) / WM_SYSKEYUP (0x0105)
    b.label("wp_c_keyup")
    b.cmp_imm(20, 0x0101, w=True); b.bcc("eq", "wp_keyup")
    b.cmp_imm(20, 0x0105, w=True); b.bcc("ne", "wp_c_lbtn")
    b.label("wp_keyup")
    b.cmp_imm(21, 256); b.bcc("hs", "wp_ret0")
    lea_data(0, "vk_to_evdev")
    ldrb_reg(0, 0, 21)
    b.cbz(0, "wp_ret0", w=True)
    b.movz(1, 0, w=True); b.bl("queue_wl_key")
    b.movz(0, 0); b.b("wp_ret")

    # WM_LBUTTONDOWN (0x0201) / WM_LBUTTONUP (0x0202)
    b.label("wp_c_lbtn")
    b.cmp_imm(20, 0x0201, w=True); b.bcc("ne", "wp_c_lbtnu")
    load_g32(0, "g_fps_mode"); b.cbz(0, "wp_lb_q", w=True)
    load_g32(0, "g_mouse_locked"); b.cbnz(0, "wp_lb_q", w=True)
    b.movz(0, 1, w=True); b.bl("set_mouse_lock")
    b.label("wp_lb_q")
    b.movz(0, 272, w=True); b.movz(1, 1, w=True); b.bl("queue_wl_button")
    b.movz(0, 0); b.b("wp_ret")

    b.label("wp_c_lbtnu")
    b.cmp_imm(20, 0x0202, w=True); b.bcc("ne", "wp_c_rbtn")
    b.movz(0, 272, w=True); b.movz(1, 0, w=True); b.bl("queue_wl_button")
    b.movz(0, 0); b.b("wp_ret")

    # WM_RBUTTONDOWN (0x0204) / WM_RBUTTONUP (0x0205) — RMB is Aim Down Sights (ADS), never unlock mouse!
    b.label("wp_c_rbtn")
    b.cmp_imm(20, 0x0204, w=True); b.bcc("ne", "wp_c_rbtnu")
    load_g32(0, "g_fps_mode"); b.cbz(0, "wp_rb_q", w=True)
    load_g32(0, "g_mouse_locked"); b.cbnz(0, "wp_rb_q", w=True)
    b.movz(0, 1, w=True); b.bl("set_mouse_lock")
    b.label("wp_rb_q")
    b.movz(0, 273, w=True); b.movz(1, 1, w=True); b.bl("queue_wl_button")
    b.movz(0, 0); b.b("wp_ret")

    b.label("wp_c_rbtnu")
    b.cmp_imm(20, 0x0205, w=True); b.bcc("ne", "wp_c_input")
    b.movz(0, 273, w=True); b.movz(1, 0, w=True); b.bl("queue_wl_button")
    b.movz(0, 0); b.b("wp_ret")

    # WM_INPUT (0x00FF) -> Raw Input 360-deg mouse look!
    b.label("wp_c_input")
    b.cmp_imm(20, 0x00FF, w=True); b.bcc("ne", "wp_def")
    b.sub_imm(31, 31, 272) # [sp+0]=sz(4B), [sp+16..271]=rawbuf(256B)
    b.str_u(31, 31, 0, w=True)
    b.mov(0, 22); b.mov_imm32(1, 0x10000003); b.movz(2, 0); b.add_imm(3, 31, 0); b.movz(4, 24, w=True)
    call_iat("GetRawInputData")
    b.ldr_u(0, 31, 0, w=True)
    b.cbz(0, "wp_inp_done", w=True)
    b.cmp_imm(0, 256, w=True); b.bcc("hi", "wp_inp_done")
    b.mov(0, 22); b.mov_imm32(1, 0x10000003); b.add_imm(2, 31, 16); b.add_imm(3, 31, 0); b.movz(4, 24, w=True)
    call_iat("GetRawInputData")
    b.ldr_u(1, 31, 0, w=True)
    b.cmp_reg(0, 1, w=True); b.bcc("ne", "wp_inp_done")
    # Check dwType == RIM_TYPEMOUSE (0) and (usFlags & MOUSE_MOVE_ABSOLUTE) == 0
    b.ldr_u(0, 31, 16, w=True); b.cbnz(0, "wp_inp_done", w=True)
    b.ldrh_u(0, 31, 16 + 24); b.movz(1, 1, w=True); b.and_reg(0, 0, 1, w=True)
    b.cbnz(0, "wp_inp_done", w=True)
    # Check g_mouse_locked || (GetForegroundWindow() == hwnd && g_fps_mode)
    load_g32(0, "g_mouse_locked"); b.cbnz(0, "wp_inp_emit", w=True)
    load_g32(0, "g_fps_mode"); b.cbz(0, "wp_inp_done", w=True)
    call_iat("GetForegroundWindow")
    b.cmp_reg(0, 19); b.bcc("ne", "wp_inp_done")
    b.label("wp_inp_emit")
    b.ldr_u(0, 31, 16 + 36, w=True) # lLastX
    b.ldr_u(1, 31, 16 + 40, w=True) # lLastY
    b.orr_reg(2, 0, 1, w=True); b.cbz(2, "wp_inp_done", w=True)
    b.bl("queue_wl_rel_motion")
    b.label("wp_inp_done")
    b.add_imm(31, 31, 272)
    b.b("wp_def") # MSDN mandates DefWindowProcA on WM_INPUT for system cleanup!

    b.label("wp_def")
    b.mov(0, 19); b.mov(1, 20, w=True); b.mov(2, 21); b.mov(3, 22)
    call_iat("DefWindowProcA")
    b.b("wp_ret")

    b.label("wp_ret0")
    b.movz(0, 0)
    b.label("wp_ret")
    b.ldp_post(21, 22, 31, 16)
    b.ldp_post(19, 20, 31, 16)
    b.ldp_post(29, 30, 31, 16)
    b.ret()

    # =========================================================================
    # 7. Pure-AArch64 WAV Bank Loader + 48 kHz Stereo winmm waveOut Audio Thread
    # =========================================================================
    # load_wav_slot(x0=arena, x1=&heap_cur, w2=slot, x3=path, w4=loop, s0=gain)
    b.align(16)
    b.label("load_wav_slot")
    b.stp_pre(29, 30, 31, -16)
    b.stp_pre(19, 20, 31, -16)
    b.stp_pre(21, 22, 31, -16)
    b.stp_pre(23, 24, 31, -16)
    b.stp_pre(25, 26, 31, -16)
    b.sub_imm(31, 31, 96) # [sp+0]=gain(4B), [sp+8]=got(4B), [sp+16..79]=hdr/chunk buf(64B)
    b.str_s(0, 31, 0)
    b.mov(19, 0)           # x19 = arena
    b.mov(20, 1)           # x20 = &heap_cur
    b.mov(21, 2, w=True)   # w21 = slot
    b.mov(22, 4, w=True)   # w22 = loop

    # CreateFileA(path, GENERIC_READ=0x80000000, FILE_SHARE_READ|WRITE=3, 0, OPEN_EXISTING=3, 0x80, 0)
    b.mov(0, 3)
    b.mov_imm32(1, 0x80000000)
    b.movz(2, 3, w=True); b.movz(3, 0); b.movz(4, 3, w=True); b.movz(5, 0x80, w=True); b.movz(6, 0)
    call_iat("CreateFileA")
    b.movn(1, 0); b.cmp_reg(0, 1); b.bcc("eq", "lwv_done")
    b.mov(23, 0)           # x23 = hFile

    # Read 12-byte RIFF/WAVE header into [sp+16]
    b.mov(0, 23); b.add_imm(1, 31, 16); b.movz(2, 12, w=True); b.add_imm(3, 31, 8); b.movz(4, 0)
    call_iat("ReadFile")
    b.ldr_u(0, 31, 8, w=True); b.cmp_imm(0, 12, w=True); b.bcc("ne", "lwv_close")
    b.ldr_u(0, 31, 16, w=True); b.mov_imm32(1, 0x46464952) # "RIFF"
    b.cmp_reg(0, 1, w=True); b.bcc("ne", "lwv_close")
    b.ldr_u(0, 31, 24, w=True); b.mov_imm32(1, 0x45564157) # "WAVE"
    b.cmp_reg(0, 1, w=True); b.bcc("ne", "lwv_close")

    # Scan chunks until "data": w24=channels, w25=sample_rate, w26=data_bytes
    b.movz(24, 0, w=True); b.movz(25, 0, w=True); b.movz(26, 0, w=True)
    b.label("lwv_chunk")
    b.mov(0, 23); b.add_imm(1, 31, 16); b.movz(2, 8, w=True); b.add_imm(3, 31, 8); b.movz(4, 0)
    call_iat("ReadFile")
    b.ldr_u(0, 31, 8, w=True); b.cmp_imm(0, 8, w=True); b.bcc("ne", "lwv_close")
    b.ldr_u(0, 31, 16, w=True) # chunk_id
    b.ldr_u(1, 31, 20, w=True) # chunk_sz
    b.mov_imm32(2, 0x20746D66) # "fmt "
    b.cmp_reg(0, 2, w=True); b.bcc("eq", "lwv_fmt")
    b.mov_imm32(2, 0x61746164) # "data"
    b.cmp_reg(0, 2, w=True); b.bcc("eq", "lwv_data")
    # Skip unknown chunk: read & discard (chunk_sz + (chunk_sz & 1)) in 64B bites
    b.movz(2, 1, w=True); b.and_reg(2, 1, 2, w=True); b.add_reg(26, 1, 2, w=True)
    b.label("lwv_skip")
    b.cbz(26, "lwv_chunk", w=True)
    b.movz(2, 64, w=True); b.cmp_reg(26, 2, w=True); b.csel(2, 26, 2, 3, w=True)
    b.mov(0, 23); b.add_imm(1, 31, 16); b.add_imm(3, 31, 8); b.movz(4, 0)
    call_iat("ReadFile")
    b.ldr_u(0, 31, 8, w=True); b.cbz(0, "lwv_close", w=True)
    b.sub_reg(26, 26, 0, w=True); b.b("lwv_skip")

    b.label("lwv_fmt")
    b.cmp_imm(1, 16, w=True); b.bcc("lo", "lwv_close")
    b.str_u(1, 31, 80, w=True) # save fmt chunk_sz
    b.mov(0, 23); b.add_imm(1, 31, 16); b.movz(2, 16, w=True); b.add_imm(3, 31, 8); b.movz(4, 0)
    call_iat("ReadFile")
    b.ldr_u(0, 31, 8, w=True); b.cmp_imm(0, 16, w=True); b.bcc("ne", "lwv_close")
    b.ldrh_u(0, 31, 16); b.cmp_imm(0, 1, w=True); b.bcc("ne", "lwv_close")  # PCM=1
    b.ldrh_u(24, 31, 18)                                                     # channels
    b.ldr_u(25, 31, 20, w=True)                                              # sample_rate
    b.ldrh_u(0, 31, 30); b.cmp_imm(0, 16, w=True); b.bcc("ne", "lwv_close") # bps=16
    b.ldr_u(1, 31, 80, w=True); b.sub_imm(26, 1, 16, w=True)
    b.b("lwv_skip")

    b.label("lwv_data")
    b.mov(26, 1, w=True) # w26 = data_bytes
    b.cbz(24, "lwv_close", w=True); b.cmp_imm(24, 2, w=True); b.bcc("hi", "lwv_close")
    b.cbz(25, "lwv_close", w=True); b.cbz(26, "lwv_close", w=True)
    # Allocate aligned offset inside arena + OFF_AUDIO_PCM_HEAP
    b.ldr_u(2, 20, 0) # heap_cur
    b.add_imm(2, 2, 31); b.lsr_imm(2, 2, 5); b.lsl_imm(2, 2, 5)
    b.add_reg(3, 2, 26); b.add_imm(3, 3, 64)
    b.mov_imm64(4, AUDIO_PCM_HEAP_MAX)
    b.cmp_reg(3, 4); b.bcc("hi", "lwv_close")
    b.str_u(2, 31, 80) # save aligned off at [sp+80]
    b.mov_imm64(4, OFF_AUDIO_PCM_HEAP); b.add_reg(4, 19, 4); b.add_reg(4, 4, 2) # dst ptr
    # ReadFile(hFile, dst, data_bytes, &got, 0)
    b.mov(0, 23); b.mov(1, 4); b.mov(2, 26, w=True); b.add_imm(3, 31, 8); b.movz(4, 0)
    call_iat("ReadFile")
    b.ldr_u(0, 31, 8, w=True) # got
    b.cmp_imm(0, 4, w=True); b.bcc("lo", "lwv_close")
    # Update *heap_cur = off + got + 32
    b.ldr_u(2, 31, 80)
    b.add_reg(3, 2, 0); b.add_imm(3, 3, 32); b.str_u(3, 20, 0)
    # Fill AudioClipDesc at arena + OFF_AUDIO_CLIPS + slot * 32
    b.mov_imm64(4, OFF_AUDIO_CLIPS); b.add_reg(4, 19, 4); b.add_reg(4, 4, 21, lsl=5)
    b.mov_imm64(5, OFF_AUDIO_PCM_HEAP); b.add_reg(5, 5, 2)
    b.str_u(5, 4, 0)           # pcm_off
    # num_frames = got / (channels * 2)
    b.lsl_imm(5, 24, 1, w=True); b.udiv(6, 0, 5, w=True)
    b.str_u(6, 4, 8, w=True)   # num_frames
    # flags = (loop ? 1 : 0) | (channels == 2 ? 2 : 0)
    b.mov(6, 22, w=True)
    b.cmp_imm(24, 2, w=True); b.bcc("ne", "lwv_mono")
    b.movz(7, 2, w=True); b.orr_reg(6, 6, 7, w=True)
    b.label("lwv_mono")
    b.str_u(6, 4, 12, w=True)  # flags
    b.ldr_s(0, 31, 0); b.str_s(0, 4, 16) # gain
    # step_q16 = (sample_rate * 65536 + 24000) / 48000
    b.lsl_imm(6, 25, 16); b.mov_imm32(7, 24000); b.add_reg(6, 6, 7)
    b.mov_imm32(7, 48000); udiv64(6, 6, 7)
    b.cbnz(6, "lwv_step_ok", w=True); b.mov_imm32(6, 65536)
    b.label("lwv_step_ok")
    b.str_u(6, 4, 20, w=True)  # step_q16

    b.label("lwv_close")
    b.mov(0, 23); call_iat("CloseHandle")
    b.label("lwv_done")
    b.add_imm(31, 31, 96)
    b.ldp_post(25, 26, 31, 16)
    b.ldp_post(23, 24, 31, 16)
    b.ldp_post(21, 22, 31, 16)
    b.ldp_post(19, 20, 31, 16)
    b.ldp_post(29, 30, 31, 16)
    b.ret()

    # load_shoothouse_audio_bank(x0 = arena)
    b.label("load_shoothouse_audio_bank")
    b.stp_pre(29, 30, 31, -16)
    b.stp_pre(19, 20, 31, -16)
    b.sub_imm(31, 31, 16) # [sp+0] = heap_cur = 0
    b.str_u(31, 31, 0)
    b.mov(19, 0)
    for idx, (slot, loop, gain, _) in enumerate(AUDIO_BANK):
        b.mov(0, 19)
        b.add_imm(1, 31, 0)
        b.movz(2, slot, w=True)
        lea_data(3, f"s_wav_{idx}")
        b.movz(4, loop, w=True)
        b.load_f32(0, gain, tmp_w=5)
        b.bl("load_wav_slot")

    # Pitch-shifted combo/bounce aliases (slots 8, 9 from slot 3; slot 10 from slot 2)
    b.mov_imm64(4, OFF_AUDIO_CLIPS); b.add_reg(4, 19, 4)
    # Slot 3 -> 8 (+2 st = *1.122462) and 9 (+4 st = *1.259921)
    b.add_imm(5, 4, 3 * 32)
    b.ldr_u(0, 5, 0); b.cbz(0, "lsab_no3")
    b.ldp(0, 1, 5, 0); b.ldp(2, 3, 5, 16)
    b.add_imm(6, 4, 8 * 32); b.stp(0, 1, 6, 0); b.stp(2, 3, 6, 16)
    b.ldr_u(7, 5, 20, w=True); b.scvtf_s_w(0, 7); b.load_f32(1, 1.122462, tmp_w=8); b.fmul(0, 0, 1); b.fcvtas_w_s(7, 0); b.str_u(7, 6, 20, w=True)
    b.add_imm(6, 4, 9 * 32); b.stp(0, 1, 6, 0); b.stp(2, 3, 6, 16)
    b.ldr_u(7, 5, 20, w=True); b.scvtf_s_w(0, 7); b.load_f32(1, 1.259921, tmp_w=8); b.fmul(0, 0, 1); b.fcvtas_w_s(7, 0); b.str_u(7, 6, 20, w=True)
    b.label("lsab_no3")
    # Slot 2 -> 10 (*1.083, gain=0.65)
    b.add_imm(5, 4, 2 * 32)
    b.ldr_u(0, 5, 0); b.cbz(0, "lsab_no2")
    b.ldp(0, 1, 5, 0); b.ldp(2, 3, 5, 16)
    b.add_imm(6, 4, 10 * 32); b.stp(0, 1, 6, 0); b.stp(2, 3, 6, 16)
    b.ldr_u(7, 5, 20, w=True); b.scvtf_s_w(0, 7); b.load_f32(1, 1.083, tmp_w=8); b.fmul(0, 0, 1); b.fcvtas_w_s(7, 0); b.str_u(7, 6, 20, w=True)
    b.load_f32(0, 0.65, tmp_w=8); b.str_s(0, 6, 16)
    b.label("lsab_no2")

    b.add_imm(31, 31, 16)
    b.ldp_post(19, 20, 31, 16)
    b.ldp_post(29, 30, 31, 16)
    b.ret()

    # win32_audio_thread(x0 = unused) -> DWORD 0
    b.align(16)
    b.label("win32_audio_thread")
    b.stp_pre(29, 30, 31, -16)
    b.stp_pre(19, 20, 31, -16)
    b.stp_pre(21, 22, 31, -16)
    b.sub_imm(31, 31, 96) # [sp+0..63]=d8..d15 save, [sp+64..87]=WAVEFORMATEX
    stp_d_off(8, 9, 31, 0); stp_d_off(10, 11, 31, 16)
    stp_d_off(12, 13, 31, 32); stp_d_off(14, 15, 31, 48)

    call_iat("GetCurrentThread")
    b.movz(1, 15, w=True) # THREAD_PRIORITY_TIME_CRITICAL
    call_iat("SetThreadPriority")

    # Build WAVEFORMATEX at sp+64 (48000 Hz, 16-bit stereo PCM)
    b.stp(31, 31, 31, 64); b.str_u(31, 31, 80)
    b.mov_imm32(0, (2 << 16) | 1); b.str_u(0, 31, 64, w=True)     # PCM=1, ch=2
    b.mov_imm32(0, 48000);         b.str_u(0, 31, 68, w=True)     # sr=48000
    b.mov_imm32(0, 192000);        b.str_u(0, 31, 72, w=True)     # avgBytes=192000
    b.mov_imm32(0, (16 << 16) | 4); b.str_u(0, 31, 76, w=True)    # align=4, bps=16

    # g_audio_event = CreateEventA(0, 0, 0, 0)
    b.movz(0, 0); b.movz(1, 0); b.movz(2, 0); b.movz(3, 0)
    call_iat("CreateEventA")
    store_g64(0, "g_audio_event")
    b.mov(19, 0) # x19 = hEvent

    # waveOutOpen(&g_waveout, WAVE_MAPPER=-1, &wfx, hEvent, 0, CALLBACK_EVENT=0x50000)
    lea_data(0, "g_waveout")
    b.movn(1, 0, w=True)
    b.add_imm(2, 31, 64)
    b.mov(3, 19)
    b.movz(4, 0)
    b.mov_imm32(5, 0x00050000)
    call_iat("waveOutOpen")
    b.cbnz(0, "wat_fail_ev", w=True)

    # Prepare & submit 4 x 512-frame (2048-byte) WAVEHDR buffers (each WAVEHDR = 48B)
    lea_data(20, "g_whdr")
    lea_data(21, "g_abuf")
    b.movz(22, 0, w=True)
    b.label("wat_prep_lp")
    b.cmp_imm(22, 4, w=True); b.bcc("hs", "wat_loop")
    b.movz(0, 48, w=True); b.mul(1, 22, 0); b.add_reg(1, 20, 1) # &g_whdr[i]
    b.lsl_imm(2, 22, 11); b.add_reg(2, 21, 2)                   # g_abuf[i] (2048B each)
    b.stp(31, 31, 1, 0); b.stp(31, 31, 1, 16); b.stp(31, 31, 1, 32)
    b.str_u(2, 1, 0)                                            # lpData
    b.mov_imm32(3, 2048); b.str_u(3, 1, 8, w=True)              # dwBufferLength
    b.str_u(1, 31, 88) # save &g_whdr[i]
    load_g64(0, "g_waveout"); b.movz(2, 48, w=True); call_iat("waveOutPrepareHeader")
    load_g64(0, "g_waveout"); b.ldr_u(1, 31, 88); b.movz(2, 48, w=True); call_iat("waveOutWrite")
    b.add_imm(22, 22, 1, w=True); b.b("wat_prep_lp")

    b.label("wat_loop")
    load_g32(0, "g_audio_stop"); b.cbnz(0, "wat_stop", w=True)
    b.mov(0, 19); b.movz(1, 20, w=True); call_iat("WaitForSingleObject")
    load_g32(0, "g_audio_stop"); b.cbnz(0, "wat_stop", w=True)
    b.movz(22, 0, w=True)
    b.label("wat_buf_lp")
    b.cmp_imm(22, 4, w=True); b.bcc("hs", "wat_loop")
    b.movz(0, 48, w=True); b.mul(1, 22, 0); b.add_reg(1, 20, 1) # &g_whdr[i]
    b.ldr_u(2, 1, 24, w=True) # dwFlags
    b.movz(3, 1, w=True); b.and_reg(2, 2, 3, w=True) # WHDR_DONE
    b.cbz(2, "wat_buf_next", w=True)
    b.str_u(1, 31, 88)
    load_g64(0, "g_arena_base"); b.cbz(0, "wat_buf_w")
    load_g64(1, "g_state_base"); b.cbz(1, "wat_buf_w")
    b.lsl_imm(2, 22, 11); b.add_reg(2, 21, 2) # pcm_out = g_abuf[i]
    b.movz(3, 512, w=True)
    b.bl("audio_mix_block")
    b.label("wat_buf_w")
    load_g64(0, "g_waveout"); b.ldr_u(1, 31, 88); b.movz(2, 48, w=True)
    call_iat("waveOutWrite")
    b.label("wat_buf_next")
    b.add_imm(22, 22, 1, w=True); b.b("wat_buf_lp")

    b.label("wat_stop")
    load_g64(0, "g_waveout"); call_iat("waveOutReset")
    b.movz(22, 0, w=True)
    b.label("wat_unprep")
    b.cmp_imm(22, 4, w=True); b.bcc("hs", "wat_close")
    b.movz(0, 48, w=True); b.mul(1, 22, 0); b.add_reg(1, 20, 1)
    load_g64(0, "g_waveout"); b.movz(2, 48, w=True); call_iat("waveOutUnprepareHeader")
    b.add_imm(22, 22, 1, w=True); b.b("wat_unprep")
    b.label("wat_close")
    load_g64(0, "g_waveout"); call_iat("waveOutClose")
    store_g64(31, "g_waveout")
    b.label("wat_fail_ev")
    b.cbz(19, "wat_exit")
    b.mov(0, 19); call_iat("CloseHandle")
    store_g64(31, "g_audio_event")
    b.label("wat_exit")
    ldp_d_off(8, 9, 31, 0); ldp_d_off(10, 11, 31, 16)
    ldp_d_off(12, 13, 31, 32); ldp_d_off(14, 15, 31, 48)
    b.add_imm(31, 31, 96)
    b.ldp_post(21, 22, 31, 16)
    b.ldp_post(19, 20, 31, 16)
    b.ldp_post(29, 30, 31, 16)
    b.movz(0, 0)
    b.ret()

    # win32_start_audio()
    b.label("win32_start_audio")
    b.stp_pre(29, 30, 31, -16)
    load_g64(0, "g_audio_thread"); b.cbnz(0, "wsa_done")
    load_g64(0, "g_arena_base");   b.cbz(0, "wsa_done")
    b.bl("load_shoothouse_audio_bank")
    store_g32(31, "g_audio_stop")
    b.movz(0, 0); b.mov_imm32(1, 65536); b.adr(2, "win32_audio_thread")
    b.movz(3, 0); b.movz(4, 0); b.movz(5, 0)
    call_iat("CreateThread")
    store_g64(0, "g_audio_thread")
    b.label("wsa_done")
    b.ldp_post(29, 30, 31, 16)
    b.ret()

    # win32_stop_audio()
    b.label("win32_stop_audio")
    b.stp_pre(29, 30, 31, -16)
    load_g64(0, "g_audio_thread"); b.cbz(0, "wstop_done")
    b.movz(1, 1, w=True); store_g32(1, "g_audio_stop")
    load_g64(0, "g_audio_event"); b.cbz(0, "wstop_wait")
    call_iat("SetEvent")
    b.label("wstop_wait")
    load_g64(0, "g_audio_thread"); b.mov_imm32(1, 1500); call_iat("WaitForSingleObject")
    load_g64(0, "g_audio_thread"); call_iat("CloseHandle")
    store_g64(31, "g_audio_thread")
    b.label("wstop_done")
    b.ldp_post(29, 30, 31, 16)
    b.ret()

    # =========================================================================
    # 8. win32_ensure_window(): DPI-Aware Native Window + Raw Input + Audio
    # =========================================================================
    b.align(16)
    b.label("win32_ensure_window")
    b.stp_pre(29, 30, 31, -16)
    b.stp_pre(19, 20, 31, -16)
    b.sub_imm(31, 31, 144) # [sp+0..31]=CreateWindowExA stack args, [sp+32..103]=WNDCLASSA(72B), [sp+112..127]=RECT(16B), [sp+128..143]=RAWINPUTDEVICE(16B)

    load_g64(0, "g_hwnd"); b.cbnz(0, "wew_done")
    b.mov_imm32(0, 1280); store_g32(0, "g_win_w")
    b.mov_imm32(0, 720);  store_g32(0, "g_win_h")
    load_g64(1, "g_state_base"); b.cbz(1, "wew_sz_ok")
    b.ldr_u(0, 1, ST_WIN_W, w=True); b.cmp_imm(0, 128, w=True); b.bcc("lo", "wew_h")
    store_g32(0, "g_win_w")
    b.label("wew_h")
    b.ldr_u(0, 1, ST_WIN_H, w=True); b.cmp_imm(0, 128, w=True); b.bcc("lo", "wew_fps")
    store_g32(0, "g_win_h")
    b.label("wew_fps")
    b.ldr_u(0, 1, ST_FPS_ON, w=True); b.cmp_imm(0, 0, w=True)
    b.movz(2, 1, w=True); b.csel(0, 2, 31, 1, w=True) # ne -> 1 else 0
    store_g32(0, "g_fps_mode")
    b.label("wew_sz_ok")

    # Zero WNDCLASSA at sp+32 (72 bytes -> 80 bytes)
    for off in range(32, 112, 16):
        b.stp(31, 31, 31, off)
    b.movz(0, 3, w=True); b.str_u(0, 31, 32, w=True) # style = CS_HREDRAW | CS_VREDRAW
    b.adr(0, "win32_wndproc"); b.str_u(0, 31, 40)    # lpfnWndProc
    b.movz(0, 0); call_iat("GetModuleHandleA")
    b.mov(19, 0)                                      # x19 = hInstance
    b.str_u(19, 31, 56)                               # hInstance
    b.movz(0, 0); b.mov_imm32(1, 32512); call_iat("LoadCursorA") # IDC_ARROW
    b.str_u(0, 31, 72)                                # hCursor
    lea_data(0, "s_win_class"); b.str_u(0, 31, 96)    # lpszClassName
    b.add_imm(0, 31, 32); call_iat("RegisterClassA")

    # RECT rc = {0, 0, g_win_w, g_win_h} at sp+112
    b.stp(31, 31, 31, 112)
    load_g32(0, "g_win_w"); b.str_u(0, 31, 120, w=True)
    load_g32(0, "g_win_h"); b.str_u(0, 31, 124, w=True)
    call_iat("GetDpiForSystem")
    b.mov(4, 0, w=True)                # dpi
    b.add_imm(0, 31, 112)              # &rc
    b.mov_imm32(1, 0x10CF0000)         # WS_OVERLAPPEDWINDOW | WS_VISIBLE
    b.movz(2, 0, w=True)               # bMenu = FALSE
    b.movz(3, 0, w=True)               # dwExStyle = 0
    call_iat("AdjustWindowRectExForDpi")

    # CreateWindowExA(0, cls, title, style, CW_USEDEFAULT, CW_USEDEFAULT, w, h, 0, 0, hInst, 0)
    b.str_u(31, 31, 0); b.str_u(31, 31, 8); b.str_u(19, 31, 16); b.str_u(31, 31, 24)
    b.movz(0, 0, w=True)
    lea_data(1, "s_win_class")
    lea_data(2, "s_win_title")
    b.mov_imm32(3, 0x10CF0000)
    b.mov_imm32(4, 0x80000000)         # CW_USEDEFAULT
    b.mov_imm32(5, 0x80000000)
    b.ldr_u(6, 31, 120, w=True); b.ldr_u(8, 31, 112, w=True); b.sub_reg(6, 6, 8, w=True)
    b.ldr_u(7, 31, 124, w=True); b.ldr_u(8, 31, 116, w=True); b.sub_reg(7, 7, 8, w=True)
    call_iat("CreateWindowExA")
    store_g64(0, "g_hwnd")
    b.mov(20, 0)
    b.cbz(20, "wew_done")

    b.mov(0, 20); b.movz(1, 5, w=True); call_iat("ShowWindow")   # SW_SHOW
    b.mov(0, 20); call_iat("UpdateWindow")
    b.mov(0, 20); call_iat("SetForegroundWindow")

    # Sync actual physical client dimensions after creation!
    b.mov(0, 20); b.add_imm(1, 31, 112); call_iat("GetClientRect")
    b.ldr_u(0, 31, 120, w=True); b.ldr_u(1, 31, 124, w=True)
    b.cmp_imm(0, 64, w=True); b.bcc("lo", "wew_rid")
    b.cmp_imm(1, 64, w=True); b.bcc("lo", "wew_rid")
    store_g32(0, "g_win_w"); store_g32(1, "g_win_h")
    store_g32(31, "g_pending_cfg_w"); store_g32(31, "g_pending_cfg_h")

    # Register Raw Input Mouse at sp+128
    b.label("wew_rid")
    b.mov_imm32(0, (2 << 16) | 1); b.str_u(0, 31, 128, w=True) # UsagePage=1, Usage=2
    b.str_u(31, 31, 132, w=True)                               # dwFlags=0
    b.str_u(20, 31, 136)                                       # hwndTarget
    b.add_imm(0, 31, 128); b.movz(1, 1, w=True); b.movz(2, 16, w=True)
    call_iat("RegisterRawInputDevices")

    # Start live 48 kHz 16-bit stereo AArch64 audio!
    b.bl("win32_start_audio")

    b.label("wew_done")
    b.add_imm(31, 31, 144)
    b.ldp_post(19, 20, 31, 16)
    b.ldp_post(29, 30, 31, 16)
    b.ret()

    # =========================================================================
    # 9. wl_parse_tx(x0=buf, x1=len) & win32_pump_messages()
    # =========================================================================
    b.align(16)
    b.label("wl_parse_tx")
    b.stp_pre(29, 30, 31, -16)
    b.stp_pre(19, 20, 31, -16)
    b.stp_pre(21, 22, 31, -16)
    b.mov(19, 0) # buf
    b.mov(20, 1) # len
    b.movz(21, 0) # pos

    b.label("wpt_lp")
    b.add_imm(0, 21, 8); b.cmp_reg(0, 20); b.bcc("hi", "wpt_done")
    b.add_reg(22, 19, 21)         # x22 = msg ptr
    b.ldr_u(0, 22, 0, w=True)     # w0 = obj
    b.ldr_u(1, 22, 4, w=True)     # w1 = hdr
    b.lsr_imm(2, 1, 16, w=True)   # w2 = sz
    b.mov_imm32(3, 0xFFFF); b.and_reg(3, 1, 3, w=True) # w3 = op
    b.cmp_imm(2, 8, w=True); b.bcc("lo", "wpt_done")
    b.add_reg(4, 21, 2); b.cmp_reg(4, 20); b.bcc("hi", "wpt_done")

    # obj==8 && op==0 && sz>=32 -> wl_shm_pool.create_buffer
    b.cmp_imm(0, 8, w=True); b.bcc("ne", "wpt_chk_surf")
    b.cbnz(3, "wpt_next", w=True)
    b.cmp_imm(2, 32, w=True); b.bcc("lo", "wpt_next")
    # Store in g_wl_bufs[id & 31] (32B stride: +0 id, +4 off, +8 w, +12 h, +16 stride)
    b.ldr_u(4, 22, 8, w=True)  # id
    b.movz(5, 31, w=True); b.and_reg(5, 4, 5, w=True)
    lea_data(6, "g_wl_bufs")
    b.add_reg(6, 6, 5, lsl=5)
    b.str_u(4, 6, 0, w=True)
    b.ldr_u(5, 22, 12, w=True); b.str_u(5, 6, 4, w=True)  # off
    b.ldr_u(5, 22, 16, w=True); b.str_u(5, 6, 8, w=True)  # w
    b.ldr_u(5, 22, 20, w=True); b.str_u(5, 6, 12, w=True) # h
    b.ldr_u(5, 22, 24, w=True); b.str_u(5, 6, 16, w=True) # stride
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
    # Save sz (w2) across calls on stack!
    b.sub_imm(31, 31, 16); b.str_u(2, 31, 0, w=True)
    load_g64(4, "g_hwnd"); b.cbnz(4, "wpt_has_win")
    b.bl("win32_ensure_window")
    load_g32(0, "g_win_w"); load_g32(1, "g_win_h"); b.bl("queue_xdg_configure")
    b.label("wpt_has_win")
    load_g32(0, "g_pending_buf_id"); b.cbz(0, "wpt_com_dn", w=True)
    store_g32(31, "g_pending_buf_id")
    b.bl("win32_present_buffer")
    b.label("wpt_com_dn")
    b.ldr_u(2, 31, 0, w=True); b.add_imm(31, 31, 16)
    b.b("wpt_next")

    # obj==14 && op==2 (xdg_toplevel.set_title)
    b.label("wpt_chk_title")
    b.cmp_imm(0, 14, w=True); b.bcc("ne", "wpt_next")
    b.cmp_imm(3, 2, w=True);  b.bcc("ne", "wpt_next")
    b.cmp_imm(2, 12, w=True); b.bcc("lo", "wpt_next")
    load_g64(4, "g_hwnd"); b.cbz(4, "wpt_next")
    b.sub_imm(31, 31, 272) # [sp+0]=sz, [sp+16..271]=title[256]
    b.str_u(2, 31, 0, w=True)
    b.ldr_u(5, 22, 8, w=True) # slen
    b.cbz(5, "wpt_t_dn", w=True)
    b.cmp_imm(5, 255, w=True); b.movz(6, 255, w=True); b.csel(5, 5, 6, 3, w=True) # min(slen, 255)
    b.add_imm(6, 22, 12); b.add_imm(7, 31, 16); b.movz(8, 0, w=True)
    b.label("wpt_t_cp")
    b.cmp_reg(8, 5, w=True); b.bcc("hs", "wpt_t_z")
    ldrb_reg(9, 6, 8); strb_reg(9, 7, 8)
    b.add_imm(8, 8, 1, w=True); b.b("wpt_t_cp")
    b.label("wpt_t_z")
    strb_reg(31, 7, 8)
    load_g64(0, "g_hwnd"); b.add_imm(1, 31, 16); call_iat("SetWindowTextA")
    b.label("wpt_t_dn")
    b.ldr_u(2, 31, 0, w=True); b.add_imm(31, 31, 272)

    b.label("wpt_next")
    b.add_reg(21, 21, 2)
    b.b("wpt_lp")

    b.label("wpt_done")
    b.ldp_post(21, 22, 31, 16)
    b.ldp_post(19, 20, 31, 16)
    b.ldp_post(29, 30, 31, 16)
    b.ret()

    # win32_pump_messages()
    b.label("win32_pump_messages")
    b.stp_pre(29, 30, 31, -16)
    b.sub_imm(31, 31, 64) # MSG (48B)
    b.label("wpm_lp")
    b.add_imm(0, 31, 0); b.movz(1, 0); b.movz(2, 0, w=True); b.movz(3, 0, w=True); b.movz(4, 1, w=True) # PM_REMOVE
    call_iat("PeekMessageA")
    b.cbz(0, "wpm_cfg", w=True)
    b.add_imm(0, 31, 0); call_iat("TranslateMessage")
    b.add_imm(0, 31, 0); call_iat("DispatchMessageA")
    b.b("wpm_lp")
    b.label("wpm_cfg")
    load_g32(0, "g_pending_cfg_w"); load_g32(1, "g_pending_cfg_h")
    b.cmp_imm(0, 64, w=True); b.bcc("lo", "wpm_done")
    b.cmp_imm(1, 64, w=True); b.bcc("lo", "wpm_done")
    store_g32(31, "g_pending_cfg_w"); store_g32(31, "g_pending_cfg_h")
    b.bl("queue_xdg_configure")
    b.label("wpm_done")
    b.add_imm(31, 31, 64)
    b.ldp_post(29, 30, 31, 16)
    b.ret()

    # =========================================================================
    # 10. win32_syscall_dispatch(x0 = Win32RegFrame*)
    # =========================================================================
    b.align(16)
    b.label("win32_syscall_dispatch")
    b.stp_pre(29, 30, 31, -16)
    b.stp_pre(19, 20, 31, -16)
    b.stp_pre(21, 22, 31, -16)
    b.stp_pre(23, 24, 31, -16)
    b.mov(19, 0)              # x19 = frame
    b.ldr_u(20, 19, 8 * 8)    # x20 = nr = frame->x[8]

    # --- 46: ftruncate(fd, len) ---
    b.cmp_imm(20, 46); b.bcc("ne", "sc_56")
    b.ldr_u(0, 19, 0)
    b.cmp_imm(0, 251); b.bcc("ne", "wsc_ret0")
    b.ldr_u(1, 19, 8); store_g64(1, "g_shm_size")
    b.b("wsc_ret0")

    # --- 56: openat(dirfd, path, flags, mode) ---
    b.label("sc_56")
    b.cmp_imm(20, 56); b.bcc("ne", "sc_57")
    b.ldr_u(0, 19, 8)          # path
    b.ldr_u(1, 19, 16, w=True) # flags
    b.movz(2, 0x41, w=True); b.and_reg(1, 1, 2, w=True)
    b.cbnz(1, "sc56_wr", w=True)
    b.mov_imm32(1, 0x80000000) # GENERIC_READ
    b.movz(2, 3, w=True); b.movz(3, 0); b.movz(4, 3, w=True); b.movz(5, 0x80, w=True); b.movz(6, 0)
    b.b("sc56_call")
    b.label("sc56_wr")
    b.mov_imm32(1, 0x40000000) # GENERIC_WRITE
    b.movz(2, 1, w=True); b.movz(3, 0); b.movz(4, 2, w=True); b.movz(5, 0x80, w=True); b.movz(6, 0)
    b.label("sc56_call")
    call_iat("CreateFileA")
    b.movn(1, 0); b.cmp_reg(0, 1); b.bcc("ne", "sc56_alloc")
    b.movn(0, 1); b.b("wsc_ret") # -2 (-ENOENT)
    b.label("sc56_alloc")
    # Lock-free CASAL slot allocation in g_fds[3..239]
    lea_data(2, "g_fds")
    b.movz(3, 3)
    b.label("sc56_lp")
    b.cmp_imm(3, 240); b.bcc("hs", "sc56_full")
    b.add_reg(4, 2, 3, lsl=3)
    b.movn(5, 0)          # expected = INVALID_HANDLE_VALUE (-1)
    b.mov(6, 0)           # desired = h
    b.casal(5, 6, 4)      # if (*x4 == -1) *x4 = h
    b.movn(7, 0); b.cmp_reg(5, 7); b.bcc("eq", "sc56_ok")
    b.add_imm(3, 3, 1); b.b("sc56_lp")
    b.label("sc56_ok")
    b.mov(0, 3); b.b("wsc_ret")
    b.label("sc56_full")
    call_iat("CloseHandle")
    b.movn(0, 23); b.b("wsc_ret") # -24 (-EMFILE)

    # --- 57: close(fd) ---
    b.label("sc_57")
    b.cmp_imm(20, 57); b.bcc("ne", "sc_62")
    b.ldr_u(0, 19, 0, w=True)
    b.cmp_imm(0, 3, w=True); b.bcc("lo", "wsc_ret0")
    b.cmp_imm(0, 240, w=True); b.bcc("hs", "wsc_ret0")
    lea_data(1, "g_fds")
    ldr_x_lsl3(2, 1, 0)
    b.movn(3, 0); b.cmp_reg(2, 3); b.bcc("eq", "wsc_ret0")
    str_x_lsl3(3, 1, 0)
    b.mov(0, 2); call_iat("CloseHandle")
    b.b("wsc_ret0")

    # --- 62: lseek(fd, offset, SEEK_SET) - the texture streamer jumps around its page file ---
    b.label("sc_62")
    b.cmp_imm(20, 62); b.bcc("ne", "sc_63")
    b.ldr_u(0, 19, 0, w=True)
    b.cmp_imm(0, 3, w=True); b.bcc("lo", "sc_ebadf")
    b.cmp_imm(0, 240, w=True); b.bcc("hs", "sc_ebadf")
    lea_data(1, "g_fds"); ldr_x_lsl3(0, 1, 0)
    b.movn(1, 0); b.cmp_reg(0, 1); b.bcc("eq", "sc_ebadf")
    b.ldr_u(21, 19, 8)                      # offset, also the result
    b.mov(1, 21); b.movz(2, 0); b.movz(3, 0, w=True) # no new-position pointer, FILE_BEGIN
    call_iat("SetFilePointerEx")
    b.cbz(0, "sc62_einval", w=True)
    b.mov(0, 21); b.b("wsc_ret")
    b.label("sc62_einval")
    b.movn(0, 21); b.b("wsc_ret")           # -22 (-EINVAL)

    # --- 63: read(fd, buf, count) ---
    b.label("sc_63")
    b.cmp_imm(20, 63); b.bcc("ne", "sc_64")
    b.ldr_u(0, 19, 0, w=True) # fd
    b.cbnz(0, "sc63_tbl", w=True)
    b.movn(0, 9, w=True); call_iat("GetStdHandle"); b.mov(21, 0); b.b("sc63_chk") # STD_INPUT_HANDLE=-10
    b.label("sc63_tbl")
    b.cmp_imm(0, 3, w=True); b.bcc("lo", "sc_ebadf")
    b.cmp_imm(0, 240, w=True); b.bcc("hs", "sc_ebadf")
    lea_data(1, "g_fds"); ldr_x_lsl3(21, 1, 0)
    b.label("sc63_chk")
    b.movn(1, 0); b.cmp_reg(21, 1); b.bcc("eq", "sc_ebadf")
    b.ldr_u(22, 19, 8)  # dst
    b.ldr_u(23, 19, 16) # want
    b.movz(24, 0)       # total
    b.sub_imm(31, 31, 16)
    b.label("sc63_lp")
    b.cmp_reg(24, 23); b.bcc("hs", "sc63_dn")
    b.sub_reg(2, 23, 24)
    b.mov_imm32(3, 0x4000000); b.cmp_reg(2, 3); b.csel(2, 3, 2, 8) # hi -> 64M else rem
    b.str_u(31, 31, 0, w=True)
    b.mov(0, 21); b.add_reg(1, 22, 24); b.add_imm(3, 31, 0); b.movz(4, 0)
    call_iat("ReadFile")
    b.cbz(0, "sc63_dn", w=True)
    b.ldr_u(0, 31, 0, w=True); b.cbz(0, "sc63_dn", w=True)
    b.add_reg(24, 24, 0); b.b("sc63_lp")
    b.label("sc63_dn")
    b.add_imm(31, 31, 16)
    b.mov(0, 24); b.b("wsc_ret")

    # --- 64: write(fd, buf, count) ---
    b.label("sc_64")
    b.cmp_imm(20, 64); b.bcc("ne", "sc_67")
    b.ldr_u(0, 19, 0, w=True)
    b.cmp_imm(0, 1, w=True); b.bcc("ne", "sc64_e2")
    b.movn(0, 10, w=True); call_iat("GetStdHandle"); b.mov(21, 0); b.b("sc64_chk") # -11 stdout
    b.label("sc64_e2")
    b.cmp_imm(0, 2, w=True); b.bcc("ne", "sc64_tbl")
    b.movn(0, 11, w=True); call_iat("GetStdHandle"); b.mov(21, 0); b.b("sc64_chk") # -12 stderr
    b.label("sc64_tbl")
    b.cmp_imm(0, 3, w=True); b.bcc("lo", "sc_ebadf")
    b.cmp_imm(0, 240, w=True); b.bcc("hs", "sc_ebadf")
    lea_data(1, "g_fds"); ldr_x_lsl3(21, 1, 0)
    b.label("sc64_chk")
    b.movn(1, 0); b.cmp_reg(21, 1); b.bcc("eq", "sc_ebadf")
    b.ldr_u(22, 19, 8)  # src
    b.ldr_u(23, 19, 16) # len
    b.movz(24, 0)       # total
    b.sub_imm(31, 31, 16)
    b.label("sc64_lp")
    b.cmp_reg(24, 23); b.bcc("hs", "sc64_dn")
    b.sub_reg(2, 23, 24)
    b.mov_imm32(3, 0x4000000); b.cmp_reg(2, 3); b.csel(2, 3, 2, 8)
    b.str_u(31, 31, 0, w=True)
    b.mov(0, 21); b.add_reg(1, 22, 24); b.add_imm(3, 31, 0); b.movz(4, 0)
    call_iat("WriteFile")
    b.cbz(0, "sc64_dn", w=True)
    b.ldr_u(0, 31, 0, w=True); b.cbz(0, "sc64_dn", w=True)
    b.add_reg(24, 24, 0); b.b("sc64_lp")
    b.label("sc64_dn")
    b.add_imm(31, 31, 16)
    b.mov(0, 24); b.b("wsc_ret")

    # --- 67: pread64(fd, buf, count, offset) -> thread-safe OVERLAPPED ReadFile ---
    b.label("sc_67")
    b.cmp_imm(20, 67); b.bcc("ne", "sc_94")
    b.ldr_u(0, 19, 0, w=True) # fd
    b.cmp_imm(0, 3, w=True); b.bcc("lo", "sc_ebadf")
    b.cmp_imm(0, 240, w=True); b.bcc("hs", "sc_ebadf")
    lea_data(1, "g_fds"); ldr_x_lsl3(21, 1, 0)
    b.movn(1, 0); b.cmp_reg(21, 1); b.bcc("eq", "sc_ebadf")
    b.ldr_u(22, 19, 8)  # dst
    b.ldr_u(23, 19, 16) # want
    b.movz(24, 0)       # total
    b.sub_imm(31, 31, 64) # [sp+0]=got(4B), [sp+8]=cur_off(8B), [sp+16..47]=OVERLAPPED(32B)
    b.ldr_u(0, 19, 24); b.str_u(0, 31, 8)
    b.label("sc67_lp")
    b.cmp_reg(24, 23); b.bcc("hs", "sc67_dn")
    b.sub_reg(2, 23, 24)
    b.mov_imm32(3, 0x4000000); b.cmp_reg(2, 3); b.csel(2, 3, 2, 8)
    b.str_u(31, 31, 0, w=True)
    # Zero OVERLAPPED at [sp+16..47], set Offset (+16 = +32) & OffsetHigh (+20 = +36)
    b.stp(31, 31, 31, 16); b.stp(31, 31, 31, 32)
    b.ldr_u(4, 31, 8); b.add_reg(4, 4, 24)
    b.str_u(4, 31, 32, w=True)        # ov.Offset = (u32)(off + total)
    b.lsr_imm(5, 4, 32)
    b.str_u(5, 31, 36, w=True)        # ov.OffsetHigh = (u32)((off + total) >> 32)
    b.mov(0, 21); b.add_reg(1, 22, 24); b.add_imm(3, 31, 0); b.add_imm(4, 31, 16)
    call_iat("ReadFile")
    b.cbz(0, "sc67_dn", w=True)
    b.ldr_u(0, 31, 0, w=True); b.cbz(0, "sc67_dn", w=True)
    b.add_reg(24, 24, 0); b.b("sc67_lp")
    b.label("sc67_dn")
    b.add_imm(31, 31, 64)
    b.mov(0, 24); b.b("wsc_ret")

    b.label("sc_ebadf")
    b.movn(0, 8); b.b("wsc_ret") # -9 (-EBADF)

    # --- 94: exit_group(code) ---
    b.label("sc_94")
    b.cmp_imm(20, 94); b.bcc("ne", "sc_98")
    b.bl("win32_stop_audio")
    b.movz(0, 0, w=True); b.bl("set_mouse_lock")
    b.ldr_u(0, 19, 0, w=True)
    call_iat("ExitProcess")

    # --- 98: futex(uaddr, op, val) ---
    b.label("sc_98")
    b.cmp_imm(20, 98); b.bcc("ne", "sc_113")
    b.ldr_u(0, 19, 0)           # uaddr
    b.ldr_u(1, 19, 8, w=True)   # op
    b.movz(2, 0x7F, w=True); b.and_reg(1, 1, 2, w=True)
    b.ldr_u(2, 19, 16, w=True)  # val
    b.cbnz(1, "sc98_wake", w=True)
    # FUTEX_WAIT -> WaitOnAddress(uaddr, &val, 4, INFINITE)
    b.sub_imm(31, 31, 16); b.str_u(2, 31, 0, w=True)
    b.add_imm(1, 31, 0); b.movz(2, 4); b.movn(3, 0, w=True)
    call_iat("WaitOnAddress")
    b.add_imm(31, 31, 16)
    b.b("wsc_ret0")
    b.label("sc98_wake")
    b.cmp_imm(1, 1, w=True); b.bcc("ne", "wsc_ret0")
    b.mov(21, 2, w=True)
    b.cmp_imm(2, 1, w=True); b.bcc("ne", "sc98_all")
    call_iat("WakeByAddressSingle"); b.mov(0, 21, w=True); b.b("wsc_ret")
    b.label("sc98_all")
    call_iat("WakeByAddressAll"); b.mov(0, 21, w=True); b.b("wsc_ret")

    # --- 113: clock_gettime(clk_id, timespec*) ---
    b.label("sc_113")
    b.cmp_imm(20, 113); b.bcc("ne", "sc_122")
    b.sub_imm(31, 31, 16)
    b.add_imm(0, 31, 0); call_iat("QueryPerformanceCounter")
    b.ldr_u(0, 31, 0) # now
    load_g64(1, "g_qpc_freq")
    udiv64(2, 0, 1)   # sec = now / freq
    msub64(3, 2, 1, 0) # rem = now - sec * freq
    b.mov_imm32(4, 1000000000)
    b.mul(3, 3, 4); udiv64(3, 3, 1) # nsec = (rem * 1e9) / freq
    b.ldr_u(5, 19, 8) # ts*
    b.stp(2, 3, 5, 0)
    b.add_imm(31, 31, 16)
    b.b("wsc_ret0")

    # --- 122: sched_setaffinity(pid, sz, mask*) ---
    b.label("sc_122")
    b.cmp_imm(20, 122); b.bcc("ne", "sc_198")
    b.ldr_u(21, 19, 16); b.cbz(21, "wsc_ret0")
    b.ldr_u(21, 21, 0);  b.cbz(21, "wsc_ret0")
    b.sub_imm(31, 31, 16) # [sp+0]=proc_mask, [sp+8]=sys_mask
    call_iat("GetCurrentProcess")
    b.add_imm(1, 31, 0); b.add_imm(2, 31, 8)
    call_iat("GetProcessAffinityMask")
    b.cbz(0, "sc122_dn", w=True)
    b.ldr_u(0, 31, 0); b.and_reg(21, 21, 0)
    b.cbz(21, "sc122_dn")
    call_iat("GetCurrentThread"); b.mov(1, 21); call_iat("SetThreadAffinityMask")
    call_iat("GetCurrentThread"); b.movz(1, 2, w=True); call_iat("SetThreadPriority") # THREAD_PRIORITY_HIGHEST
    b.label("sc122_dn")
    b.add_imm(31, 31, 16)
    b.b("wsc_ret0")

    # --- 198: socket() -> FD_WL_SOCK (250) ---
    b.label("sc_198")
    b.cmp_imm(20, 198); b.bcc("ne", "sc_203")
    b.movz(0, 250); b.b("wsc_ret")

    # --- 203: connect() -> advertise 7 Wayland globals + sync callback ---
    b.label("sc_203")
    b.cmp_imm(20, 203); b.bcc("ne", "sc_206")
    store_g64(31, "g_rx_len")
    for gname, sym, gver in [
        (1, "s_wl_comp", 4),
        (2, "s_wl_shm", 1),
        (3, "s_wl_xdg", 1),
        (4, "s_wl_vp", 1),
        (5, "s_wl_seat", 1),
        (6, "s_wl_relp", 1),
        (7, "s_wl_pcon", 1),
    ]:
        b.movz(0, gname, w=True); lea_data(1, sym); b.movz(2, gver, w=True)
        b.bl("queue_wl_global")
    b.movz(0, 3, w=True); b.bl("queue_wl_callback_done")
    b.b("wsc_ret0")

    # --- 206: sendto(wl_sock, buf, len) ---
    b.label("sc_206")
    b.cmp_imm(20, 206); b.bcc("ne", "sc_207")
    b.ldr_u(0, 19, 8); b.ldr_u(1, 19, 16); b.mov(21, 1)
    b.bl("wl_parse_tx")
    b.mov(0, 21); b.b("wsc_ret")

    # --- 207: recvfrom(wl_sock, dst, max_len, flags) ---
    b.label("sc_207")
    b.cmp_imm(20, 207); b.bcc("ne", "sc_211")
    b.ldr_u(21, 19, 8)          # dst
    b.ldr_u(22, 19, 16)         # max_len
    b.ldr_u(23, 19, 24, w=True) # flags
    b.bl("win32_pump_messages")
    load_g64(0, "g_rx_len"); b.cbnz(0, "sc207_copy")
    b.movz(1, 0x40, w=True); b.and_reg(1, 23, 1, w=True); b.cbnz(1, "sc207_empty", w=True)
    load_g32(0, "g_win_closed"); b.cbnz(0, "sc207_empty", w=True)
    load_g32(24, "g_pending_frame_cb"); b.cbz(24, "sc207_slp", w=True)
    call_iat("DwmFlush")
    b.bl("win32_pump_messages")
    load_g32(0, "g_pending_frame_cb"); b.cbz(0, "sc207_chk", w=True)
    store_g32(31, "g_pending_frame_cb")
    b.bl("queue_wl_callback_done")
    b.b("sc207_chk")
    b.label("sc207_slp")
    b.movz(0, 1, w=True); call_iat("Sleep")
    b.bl("win32_pump_messages")
    b.label("sc207_chk")
    load_g64(0, "g_rx_len"); b.cbz(0, "sc207_empty")

    b.label("sc207_copy")
    # n = min(g_rx_len, max_len)
    b.cmp_reg(0, 22); b.csel(24, 0, 22, 3) # lo -> g_rx_len else max_len
    lea_data(1, "g_rx_buf")
    b.movz(2, 0)
    b.label("sc207_cp1")
    b.cmp_reg(2, 24); b.bcc("hs", "sc207_shift")
    ldrb_reg(3, 1, 2); strb_reg(3, 21, 2)
    b.add_imm(2, 2, 1); b.b("sc207_cp1")
    b.label("sc207_shift")
    b.sub_reg(4, 0, 24) # rem = g_rx_len - n
    store_g64(4, "g_rx_len")
    b.cbz(4, "sc207_ret_n")
    b.movz(2, 0)
    b.label("sc207_cp2")
    b.cmp_reg(2, 4); b.bcc("hs", "sc207_ret_n")
    b.add_reg(5, 2, 24); ldrb_reg(3, 1, 5); strb_reg(3, 1, 2)
    b.add_imm(2, 2, 1); b.b("sc207_cp2")
    b.label("sc207_ret_n")
    b.mov(0, 24); b.b("wsc_ret")

    b.label("sc207_empty")
    load_g32(0, "g_win_closed"); b.cbnz(0, "wsc_ret0", w=True) # EOF -> clean exit
    b.movn(0, 10); b.b("wsc_ret") # -11 (-EAGAIN)

    # --- 211: sendmsg -> 16 ---
    b.label("sc_211")
    b.cmp_imm(20, 211); b.bcc("ne", "sc_220")
    b.movz(0, 16); b.b("wsc_ret")

    # --- 220: clone(flags, child_stack) -> CreateThread(win32_worker_entry, &g_worker_args[tid]) ---
    b.label("sc_220")
    b.cmp_imm(20, 220); b.bcc("ne", "sc_222")
    b.ldr_u(21, 19, 28 * 8) # tid = frame->x[28]
    b.cmp_imm(21, 32); b.bcc("hs", "sc_enomem")
    # slot = &g_worker_args[tid] (288B each)
    b.movz(0, 288); b.mul(22, 21, 0); lea_data(1, "g_worker_args"); b.add_reg(22, 1, 22)
    b.ldr_u(0, 19, 8);  b.str_u(0, 22, 0)  # child_sp
    b.str_u(21, 22, 8)                      # tid
    # Copy frame->x[0..31] (32 qwords = 256B) into slot+0x10
    b.movz(0, 0)
    b.label("sc220_cp")
    b.cmp_imm(0, 256); b.bcc("hs", "sc220_go")
    b.add_reg(1, 19, 0); b.ldr_u(2, 1, 0)
    b.add_imm(3, 22, 16); b.add_reg(3, 3, 0); b.str_u(2, 3, 0)
    b.add_imm(0, 0, 8); b.b("sc220_cp")
    b.label("sc220_go")
    b.sub_imm(31, 31, 16); b.str_u(31, 31, 0, w=True) # win_tid
    b.movz(0, 0); b.mov_imm32(1, 65536); b.adr(2, "win32_worker_entry")
    b.mov(3, 22); b.movz(4, 0); b.add_imm(5, 31, 0)
    call_iat("CreateThread")
    b.cbz(0, "sc220_fail")
    call_iat("CloseHandle")
    b.ldr_u(0, 31, 0, w=True); b.cbnz(0, "sc220_ret", w=True); b.movz(0, 1, w=True)
    b.label("sc220_ret")
    b.add_imm(31, 31, 16); b.b("wsc_ret")
    b.label("sc220_fail")
    b.add_imm(31, 31, 16); b.b("sc_enomem")

    # --- 222: mmap(addr, len, prot, flags, fd, off) -> VirtualAlloc ---
    b.label("sc_222")
    b.cmp_imm(20, 222); b.bcc("ne", "sc_233")
    b.ldr_u(21, 19, 8)          # len
    b.ldr_u(22, 19, 16, w=True) # prot
    b.ldr_u(23, 19, 32, w=True) # fd
    b.movz(0, 4, w=True); b.and_reg(0, 22, 0, w=True)
    b.movz(3, 0x04, w=True); b.movz(4, 0x40, w=True) # PAGE_READWRITE / PAGE_EXECUTE_READWRITE
    b.cmp_imm(0, 0, w=True); b.csel(3, 4, 3, 1, w=True)
    b.movz(0, 0); b.mov(1, 21); b.mov_imm32(2, 0x3000) # MEM_COMMIT | MEM_RESERVE
    call_iat("VirtualAlloc")
    b.cbz(0, "sc_enomem")
    # If len == ARENA_BYTES && g_arena_base == 0: record arena/state/wpool!
    b.mov_imm64(1, ARENA_BYTES); b.cmp_reg(21, 1); b.bcc("ne", "sc222_shm")
    load_g64(2, "g_arena_base"); b.cbnz(2, "sc222_shm")
    store_g64(0, "g_arena_base")
    b.mov_imm64(2, OFF_STATE); b.add_reg(2, 0, 2); store_g64(2, "g_state_base")
    b.mov_imm64(2, OFF_WPOOL); b.add_reg(2, 0, 2); store_g64(2, "g_wpool_base")
    b.label("sc222_shm")
    b.cmp_imm(23, 251, w=True); b.bcc("ne", "wsc_ret")
    store_g64(0, "g_shm_base"); store_g64(21, "g_shm_size")
    b.b("wsc_ret")

    b.label("sc_enomem")
    b.movn(0, 11); b.b("wsc_ret") # -12 (-ENOMEM)

    # --- 233: madvise -> 0 ---
    b.label("sc_233")
    b.cmp_imm(20, 233); b.bcc("ne", "sc_279")
    b.b("wsc_ret0")

    # --- 279: memfd_create -> FD_WL_MEMFD (251) ---
    b.label("sc_279")
    b.cmp_imm(20, 279); b.bcc("ne", "sc_900")
    b.movz(0, 251); b.b("wsc_ret")

    # --- 900: FlushInstructionCache(ptr, len) for 24-reg Lua JIT ---
    b.label("sc_900")
    b.cmp_imm(20, 900); b.bcc("ne", "sc_enosys")
    call_iat("GetCurrentProcess")
    b.ldr_u(1, 19, 0); b.ldr_u(2, 19, 8)
    call_iat("FlushInstructionCache")
    b.b("wsc_ret0")

    b.label("sc_enosys")
    b.movn(0, 37); b.b("wsc_ret") # -38 (-ENOSYS)

    b.label("wsc_ret0")
    b.movz(0, 0)
    b.label("wsc_ret")
    b.str_u(0, 19, 0) # frame->x[0] = ret
    b.ldp_post(23, 24, 31, 16)
    b.ldp_post(21, 22, 31, 16)
    b.ldp_post(19, 20, 31, 16)
    b.ldp_post(29, 30, 31, 16)
    b.ret()


def build_pe32plus_exe():
    with open(os.path.join(SCRIPTS_DIR, "emit_m1_hex.py"), "r", encoding="utf-8") as f:
        src = f.read()

    # Hook A64HexBuilder for Windows PE32+ target without modifying Linux emit_m1_hex.py
    patch_hook = '''
def _pe_svc(self, imm=0):
    self.stp_pre(29, 30, 31, -16)
    self.bl("win32_svc_tramp")
    self.ldp_post(29, 30, 31, 16)

def _pe_dc_cvau(self, rn):
    self.nop()

def _pe_ic_ivau(self, rn):
    self.nop()

def _pe_isb(self):
    self.mov(0, 21)
    self.mov(1, 22)
    self.movz(8, 900)
    self.svc(0)

def _pe_finalize_capture(self, _unused_path, out_bin=None):
    # Guard against any accidental label collision between engine and Win32 PE runtime!
    _orig_label = self.label
    def _checked_label(name):
        assert name not in self.labels, f"Duplicate label collision in PE runtime: {name}"
        _orig_label(name)
    self.label = _checked_label
    # Append pure-AArch64 Win32 PE runtime right after NEON-3D engine!
    _EMIT_WIN32_PE_RUNTIME(self, globals())

A64HexBuilder.svc = _pe_svc
A64HexBuilder.dc_cvau = _pe_dc_cvau
A64HexBuilder.ic_ivau = _pe_ic_ivau
A64HexBuilder.isb = _pe_isb
A64HexBuilder.finalize_hex = _pe_finalize_capture
'''

    marker = "b = A64HexBuilder(base_va=0x00b0)"
    assert marker in src, "Marker not found in emit_m1_hex.py"
    # Base .text RVA = 0x1000, engine starts at RVA 0x10B0 (preserving all relative offsets!)
    patched_src = src.replace(marker, patch_hook + "\nb = A64HexBuilder(base_va=0x10b0)", 1)

    ns = {
        "__file__": os.path.join(SCRIPTS_DIR, "emit_m1_hex.py"),
        "__name__": "__main__",
        "_EMIT_WIN32_PE_RUNTIME": emit_win32_pe_runtime,
    }
    exec(compile(patched_src, os.path.join(SCRIPTS_DIR, "emit_m1_hex.py"), "exec"), ns)
    b = ns["b"]

    FILE_ALIGN = 0x200
    SECT_ALIGN = 0x1000
    IMAGE_BASE = 0x140000000
    TEXT_RVA   = 0x1000

    # .text virtual size = (b.pc - TEXT_RVA)
    text_vsize = b.pc - TEXT_RVA
    text_raw_size = ((text_vsize + FILE_ALIGN - 1) // FILE_ALIGN) * FILE_ALIGN
    data_rva = TEXT_RVA + ((text_vsize + SECT_ALIGN - 1) // SECT_ALIGN) * SECT_ALIGN

    # Build .data section (IAT + IDT + strings + LUT + zero-cost BSS)
    ds = DataSectionBuilder(data_rva)
    ds.build_imports()
    ds.add_bytes("s_zeros", b"\x00\x00\x00\x00", align=4)
    ds.add_bytes("vk_to_evdev", bytes(VK_TO_EVDEV), align=16)
    ds.add_cstr("s_win_class", "NEON3D_PE_CLASS")
    ds.add_cstr("s_win_title", "NEON-3D (Pure Hex ARM64 PE32+)")
    ds.add_cstr("s_crash_log", "build\\pe_crash.log")
    ds.add_cstr("s_wl_comp", "wl_compositor")
    ds.add_cstr("s_wl_shm",  "wl_shm")
    ds.add_cstr("s_wl_xdg",  "xdg_wm_base")
    ds.add_cstr("s_wl_vp",   "wp_viewporter")
    ds.add_cstr("s_wl_seat", "wl_seat")
    ds.add_cstr("s_wl_relp", "zwp_relative_pointer_manager_v1")
    ds.add_cstr("s_wl_pcon", "zwp_pointer_constraints_v1")
    for idx, (_s, _l, _g, wpath) in enumerate(AUDIO_BANK):
        ds.add_cstr(f"s_wav_{idx}", wpath)

    ds.freeze_raw_and_start_bss()
    # Scalar 64-bit globals
    for g in (
        "g_image_base", "g_qpc_freq", "g_arena_base", "g_state_base", "g_wpool_base",
        "g_shm_base", "g_shm_size", "g_hwnd", "g_rx_len",
        "g_audio_thread", "g_audio_event", "g_waveout",
    ):
        ds.add_bss(g, 8, align=8)
    # Scalar 32-bit globals
    for g in (
        "g_win_w", "g_win_h", "g_pending_cfg_w", "g_pending_cfg_h",
        "g_pending_buf_id", "g_last_buf_id", "g_pending_frame_cb",
        "g_last_fb_off", "g_last_fb_w", "g_last_fb_h",
        "g_serial", "g_mouse_locked", "g_fps_mode", "g_win_closed",
        "g_audio_stop",
    ):
        ds.add_bss(g, 4, align=4)
    # Arrays in BSS (zero bytes on disk!)
    ds.add_bss("g_teb_table",   32 * 8,      align=16)
    ds.add_bss("g_fds",         256 * 8,     align=16)
    ds.add_bss("g_worker_args", 32 * 288,    align=16)
    ds.add_bss("g_wl_bufs",     32 * 32,     align=16)
    ds.add_bss("g_linux_stack", 260 * 8,     align=16)
    ds.add_bss("g_cmdline_buf", 4096,        align=16)
    ds.add_bss("g_whdr",        4 * 48,      align=16)
    ds.add_bss("g_abuf",        4 * 2048,    align=16)
    ds.add_bss("g_rx_buf",      65536,       align=16)

    data_vsize = ds.bss_cur
    data_raw_size = ((ds.raw_size + FILE_ALIGN - 1) // FILE_ALIGN) * FILE_ALIGN
    data_raw = bytes(ds.raw) + b"\x00" * (data_raw_size - len(ds.raw))

    # Verify 100% Windows ARM64 ABI TEB purity: ZERO instructions in .text may write to GPR x18/w18!
    import re as _re
    _x18_writes = []
    for _rva, _item, _cmt, _fx in b.items:
        if isinstance(_item, bytes) or not _cmt:
            continue
        _m = _re.match(r"^\s*([a-z0-9_.]+)\s+(.*)$", _cmt)
        if not _m:
            continue
        _op, _ops = _m.group(1), _m.group(2)
        if _op.startswith(("str", "stp", "stnp", "st1", "cmp", "cmn", "tst", "cbz", "cbnz", "tbz", "tbnz", "b", "bl", "ret", "dc", "ic", "dmb", "dsb", "isb", "msr", "nop", "svc", "prfm", "sev", "wfe", "yield")):
            continue
        _first = _ops.split(",")[0].strip()
        if _first in ("x18", "w18"):
            _x18_writes.append((_rva, _cmt))
        elif _op.startswith("ldp"):
            _parts = [p.strip() for p in _ops.split(",")]
            if len(_parts) >= 2 and _parts[1] in ("x18", "w18"):
                _x18_writes.append((_rva, _cmt))
    assert not _x18_writes, f"Windows ARM64 ABI violation: {_x18_writes[:5]}"

    # Assemble .text with all internal + PE IAT/data fixups resolved!
    text_buf = bytearray(text_raw_size)
    for rva, item, comment, fixup in b.items:
        off = rva - TEXT_RVA
        if isinstance(item, bytes):
            text_buf[off:off + len(item)] = item
        else:
            word = item
            if fixup:
                kind, lbl = fixup
                if kind in ("b26", "b19", "b14", "adr"):
                    target = b.labels[lbl]
                    delta = target - rva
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
                    diff_pages = (target >> 12) - (rva >> 12)
                    word |= ((diff_pages & 3) << 29) | (((diff_pages >> 2) & 0x7FFFF) << 5)
                elif kind == "add_data":
                    target = ds.syms[lbl]
                    word |= ((target & 0xFFF) << 10)
                elif kind == "adrp_iat":
                    target = ds.iat_syms[lbl]
                    diff_pages = (target >> 12) - (rva >> 12)
                    word |= ((diff_pages & 3) << 29) | (((diff_pages >> 2) & 0x7FFFF) << 5)
                elif kind == "ldr_iat":
                    target = ds.iat_syms[lbl]
                    lo = target & 0xFFF
                    assert lo % 8 == 0
                    word |= ((lo // 8) << 10)
                else:
                    raise ValueError(f"Unknown fixup kind: {kind}")
            struct.pack_into("<I", text_buf, off, word)

    # Build PE32+ Header (0x200 bytes)
    hdr = bytearray(FILE_ALIGN)
    hdr[0:2] = b"MZ"
    struct.pack_into("<I", hdr, 0x3C, 0x80)
    hdr[0x80:0x84] = b"PE\x00\x00"
    # COFF Header: Machine=0xAA64 (ARM64), 2 sections, OptHdr=240, Chars=0x0022
    struct.pack_into("<HHIIIHH", hdr, 0x84, 0xAA64, 2, 0, 0, 0, 240, 0x0022)

    size_of_image = data_rva + ((data_vsize + SECT_ALIGN - 1) // SECT_ALIGN) * SECT_ALIGN
    entry_rva = b.labels["pe_entry"]
    opt = 0x98
    struct.pack_into(
        "<HBBIIIII", hdr, opt,
        0x020B, 14, 0,
        text_raw_size, data_raw_size, 0,
        entry_rva, TEXT_RVA,
    )
    struct.pack_into(
        "<QIIHHHHHHIIIIHHQQQQII", hdr, opt + 24,
        IMAGE_BASE, SECT_ALIGN, FILE_ALIGN,
        6, 0, 0, 0, 6, 0, 0,
        size_of_image, FILE_ALIGN, 0,
        3, 0x8160,  # Subsystem=CUI(3), HIGH_ENTROPY|DYNAMIC_BASE|NX_COMPAT|TS_AWARE
        0x400000, 0x400000,  # 4 MiB stack reserve & pre-committed!
        0x100000, 0x1000,
        0, 16,
    )
    # Data Directories: [1] Import Table, [12] IAT
    struct.pack_into("<II", hdr, opt + 112 + 1 * 8, ds.idt_rva, ds.idt_size)
    struct.pack_into("<II", hdr, opt + 112 + 12 * 8, ds.iat_rva, ds.iat_size)

    # Section Headers
    s1 = opt + 240
    hdr[s1:s1 + 8] = b".text\x00\x00\x00"
    struct.pack_into("<IIIIIIHHI", hdr, s1 + 8, text_vsize, TEXT_RVA, text_raw_size, FILE_ALIGN, 0, 0, 0, 0, 0x60000020)
    s2 = s1 + 40
    hdr[s2:s2 + 8] = b".data\x00\x00\x00"
    struct.pack_into("<IIIIIIHHI", hdr, s2 + 8, data_vsize, data_rva, data_raw_size, FILE_ALIGN + text_raw_size, 0, 0, 0, 0, 0xC0000040)

    pe_bytes = bytes(hdr) + bytes(text_buf) + data_raw
    out_exe = os.path.join(BUILD_DIR, "neon3d_n1x.exe")
    out_hex = os.path.join(HEX_DIR, "neon3d_n1x_pe.hex")
    with open(out_exe, "wb") as ef:
        ef.write(pe_bytes)

    # Emit human-readable .hex (matching zerolang hex format)
    with open(out_hex, "w", encoding="ascii") as hf:
        hf.write(f"# NEON-3D Pure-Hex Windows 11 ARM64 PE32+ Executable ({TARGET}, {len(pe_bytes)} bytes)\n")
        hf.write(f"# ZERO C compiler, ZERO Clang, ZERO assembler, ZERO linker, ZERO CRT, ZERO libc\n")
        hf.write(f"# Entry RVA: 0x{entry_rva:06x} (pe_entry) | Engine _start RVA: 0x{b.labels['_start']:06x}\n")
        for off in range(0, len(pe_bytes), 16):
            chunk = pe_bytes[off:off + 16]
            hf.write(" ".join(f"{byte:02x}" for byte in chunk) + "\n")

    import hashlib
    sha = hashlib.sha256(pe_bytes).hexdigest()
    print(f"Emitted 100% pure-hex Windows ARM64 PE32+ ({TARGET}):")
    print(f"  EXE : {out_exe} ({len(pe_bytes):,} bytes = {len(pe_bytes)/1024:.1f} KiB, sha256={sha[:16]}...)")
    print(f"  HEX : {out_hex}")
    print(f"  .text: {text_vsize:,} B (raw {text_raw_size:,} B) | .data: {ds.raw_size:,} B raw / {data_vsize:,} B virt (BSS)")
    print(f"  Entry: 0x{entry_rva:x} (pe_entry) | _start: 0x{b.labels['_start']:x} | audio_mix_block: 0x{b.labels['audio_mix_block']:x}")


if __name__ == "__main__":
    build_pe32plus_exe()
