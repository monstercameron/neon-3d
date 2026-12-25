#!/usr/bin/env python3
"""
Build Windows ARM64 native engine blob from scripts/emit_m1_hex.py without modifying Linux output.

Rewrites ONLY the 2 OS-privileged instruction boundaries:
  1. `svc #0` -> `stp x29, x30, [sp, #-16]!; bl win32_svc_tramp; ldp x29, x30, [sp], #16`
  2. `dc cvau` / `ic ivau` -> `nop`, and `isb` (in ljc_flush) -> custom syscall 900 (FlushInstructionCache)

Outputs:
  - build/neon3d_win32_blob.bin  (flat AArch64 executable blob, base_va=0x00b0)
  - win32/blob_syms.h            (C header with exact entry/symbol/state offsets)
"""
import os
import struct
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS_DIR = os.path.join(REPO_ROOT, "scripts")
BUILD_DIR = os.path.join(REPO_ROOT, "build")
WIN32_DIR = os.path.join(REPO_ROOT, "win32")

TARGET = os.environ.get("NEON3D_TARGET", "n1x").lower()
for _i, _a in enumerate(sys.argv[1:], 1):
    if _a == "--target" and _i + 1 < len(sys.argv):
        TARGET = sys.argv[_i + 1].lower()
    elif _a.startswith("--target="):
        TARGET = _a.split("=", 1)[1].lower()
os.environ["NEON3D_TARGET"] = TARGET

os.makedirs(BUILD_DIR, exist_ok=True)
os.makedirs(WIN32_DIR, exist_ok=True)

sys.path.insert(0, SCRIPTS_DIR)

with open(os.path.join(SCRIPTS_DIR, "emit_m1_hex.py"), "r", encoding="utf-8") as f:
    src = f.read()

# Intercept A64HexBuilder methods cleanly after class definition, before `b = A64HexBuilder(...)`
patch_hook = '''
# --- Windows ARM64 native bridge patch (injected by scripts/build_win32.py) ---
def _win32_svc(self, imm=0):
    self.stp_pre(29, 30, 31, -16)
    self.bl("win32_svc_tramp")
    self.ldp_post(29, 30, 31, 16)

def _win32_dc_cvau(self, rn):
    self.nop()

def _win32_ic_ivau(self, rn):
    self.nop()

def _win32_isb(self):
    # ljc_flush: x21 = JIT buffer base, x22 = byte length
    self.mov(0, 21)
    self.mov(1, 22)
    self.movz(8, 900)
    self.svc(0)

def _win32_finalize_blob(self, _unused_path, out_bin=None):
    # Append win32_svc_tramp and 64-bit host dispatch pointer slot
    self.align(16)
    self.label("win32_svc_tramp")
    self.stp_pre(16, 17, 31, -16)
    self.adr(16, "win32_host_entry_ptr")
    self.ldr_u(16, 16, 0)
    self.br(16)
    self.align(8)
    self.label("win32_host_entry_ptr")
    self.data(struct.pack("<Q", 0), "patched at runtime with &win32_host_entry")

    total_size = self.pc
    buf = bytearray(total_size)

    for off, item, comment, fixup in self.items:
        if isinstance(item, bytes):
            buf[off:off + len(item)] = item
        else:
            word = item
            if fixup:
                kind, lbl = fixup
                target = self.labels[lbl]
                delta = target - off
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
            struct.pack_into("<I", buf, off, word)

    blob_path = os.path.join(_WIN32_BUILD_DIR, "neon3d_win32_blob.bin")
    with open(blob_path, "wb") as bf:
        bf.write(buf)

    hdr_path = os.path.join(_WIN32_OUT_DIR, "blob_syms.h")
    with open(hdr_path, "w", encoding="ascii") as hf:
        hf.write("#pragma once\\n")
        hf.write("#include <stdint.h>\\n\\n")
        hf.write(f"#define BLOB_TOTAL_SIZE 0x{total_size:x}u\\n")
        for sym in ("_start", "worker_entry", "win32_svc_tramp", "win32_host_entry_ptr", "audio_mix_block", "audio_trigger_voice"):
            hf.write(f"#define SYM_{sym.upper()} 0x{self.labels[sym]:x}u\\n")
        hf.write(f"#define ENGINE_ARENA_BYTES 0x{ARENA_BYTES:x}ULL\\n")
        hf.write(f"#define ENGINE_OFF_WPOOL   0x{OFF_WPOOL:x}ULL\\n")
        hf.write(f"#define ENGINE_OFF_WSTACK  0x{(OFF_WSTACK if IS_N1X else OFF_WPOOL):x}ULL\\n")
        hf.write(f"#define ENGINE_OFF_STATE   0x{OFF_STATE:x}ULL\\n")
        hf.write(f"#define ENGINE_OFF_WL_RX   0x{OFF_WL_RX:x}ULL\\n")
        hf.write(f"#define ENGINE_OFF_WL_TX   0x{OFF_WL_TX:x}ULL\\n")
        for st_name in (
            "ST_RENDER_W", "ST_RENDER_H", "ST_STRIDE", "ST_WIN_W", "ST_WIN_H",
            "ST_FB_PTR", "ST_FB_BYTES", "ST_SHM_BYTES", "ST_SLOT_BYTES",
            "ST_VSYNC_ON", "ST_FRAME_CB_ID", "ST_FRAME_PENDING", "ST_FPS_ON",
            "ST_HUD_STR", "ST_HUD_LEN", "ST_KEY_MASK"
        ):
            hf.write(f"#define ENGINE_{st_name} 0x{globals()[st_name]:x}u\\n")

    print(f"Emitted Windows ARM64 blob ({TARGET}): {blob_path} ({total_size} bytes)")
    print(f"Emitted symbols header:     {hdr_path}")

    syms_path = os.path.join(_WIN32_BUILD_DIR, "neon3d_win32_syms.txt")
    with open(syms_path, "w", encoding="ascii") as sf:
        for lbl, off in sorted(self.labels.items(), key=lambda kv: (kv[1], kv[0])):
            sf.write(f"{off:08x} {lbl}\\n")
    print(f"Emitted label table:        {syms_path} ({len(self.labels)} labels)")

A64HexBuilder.svc = _win32_svc
A64HexBuilder.dc_cvau = _win32_dc_cvau
A64HexBuilder.ic_ivau = _win32_ic_ivau
A64HexBuilder.isb = _win32_isb
A64HexBuilder.finalize_hex = _win32_finalize_blob
'''

marker = "b = A64HexBuilder(base_va=0x00b0)"
assert marker in src, "Marker not found in emit_m1_hex.py"
patched_src = src.replace(marker, patch_hook + "\n" + marker, 1)

ns = {
    "__file__": os.path.join(SCRIPTS_DIR, "emit_m1_hex.py"),
    "__name__": "__main__",
    "_WIN32_BUILD_DIR": BUILD_DIR,
    "_WIN32_OUT_DIR": WIN32_DIR,
}
exec(compile(patched_src, os.path.join(SCRIPTS_DIR, "emit_m1_hex.py"), "exec"), ns)
