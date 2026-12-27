#!/usr/bin/env python3
"""
Pure-Python macOS ARM64 (Apple Silicon) Mach-O 64-bit Executable Builder.

ZERO Xcode. ZERO Clang. ZERO LLVM. ZERO ld64. ZERO codesign.

Emits valid, ad-hoc linker-signed (`LC_CODE_SIGNATURE` SHA-256 CodeDirectory,
version 0x20400, CS_ADHOC | CS_LINKER_SIGNED) ARM64 Mach-O 64-bit binaries with
`LC_DYLD_CHAINED_FIXUPS` dynamic symbol binding against macOS dyld shared cache
libraries (`/usr/lib/libSystem.B.dylib`, `libobjc.A.dylib`, `AppKit`,
`CoreGraphics`, `CoreFoundation`, `AudioToolbox`, `QuartzCore`).
"""
import hashlib
import os
import struct

PAGE_SIZE = 0x4000          # 16 KiB Apple Silicon VM page size
TEXT_VMADDR = 0x100000000   # Standard 4 GiB __PAGEZERO boundary

# Mach-O constants
MH_MAGIC_64 = 0xFEEDFACF
CPU_TYPE_ARM64 = 0x0100000C
CPU_SUBTYPE_ARM64_ALL = 0
MH_EXECUTE = 2
MH_FLAGS = 0x00200085       # MH_NOUNDEFS | MH_DYLDLINK | MH_TWOLEVEL | MH_PIE

LC_SEGMENT_64 = 0x19
LC_SYMTAB = 0x02
LC_DYSYMTAB = 0x0B
LC_LOAD_DYLIB = 0x0C
LC_LOAD_DYLINKER = 0x0E
LC_UUID = 0x1B
LC_CODE_SIGNATURE = 0x1D
LC_SOURCE_VERSION = 0x2A
LC_BUILD_VERSION = 0x32
LC_MAIN = 0x80000028
LC_DYLD_EXPORTS_TRIE = 0x80000033
LC_DYLD_CHAINED_FIXUPS = 0x80000034

VM_PROT_READ = 1
VM_PROT_WRITE = 2
VM_PROT_EXEC = 4

S_REGULAR = 0x0
S_ZEROFILL = 0x1
S_NON_LAZY_SYMBOL_POINTERS = 0x6
S_ATTR_PURE_INSTRUCTIONS = 0x80000000
S_ATTR_SOME_INSTRUCTIONS = 0x00000400

# Standard macOS system dylibs (all live in the dyld shared cache)
DYLIB_SYSTEM = "/usr/lib/libSystem.B.dylib"
DYLIB_OBJC = "/usr/lib/libobjc.A.dylib"
DYLIB_CF = "/System/Library/Frameworks/CoreFoundation.framework/Versions/A/CoreFoundation"
DYLIB_CG = "/System/Library/Frameworks/CoreGraphics.framework/Versions/A/CoreGraphics"
DYLIB_APPKIT = "/System/Library/Frameworks/AppKit.framework/Versions/C/AppKit"
DYLIB_AUDIO = "/System/Library/Frameworks/AudioToolbox.framework/Versions/A/AudioToolbox"
DYLIB_QUARTZ = "/System/Library/Frameworks/QuartzCore.framework/Versions/A/QuartzCore"


def align_up(v, a):
    return (v + a - 1) & ~(a - 1)


def pad16_name(s):
    b = s.encode("ascii")
    assert len(b) <= 16
    return b + b"\x00" * (16 - len(b))


class MachODataBuilder:
    """
    Builds the __DATA segment layout:
      - __got  (8-byte slots at offset 0 of __DATA, chained fixup binds)
      - __data (initialized constants, strings, LUTs)
      - __bss  (zero-filled globals, S_ZEROFILL, 0 bytes on disk)
    """
    def __init__(self, data_vmaddr, imports):
        """
        imports: list of (dylib_path, [c_symbol_names_without_leading_underscore])
        """
        self.data_vmaddr = data_vmaddr
        self.dylibs = []
        self.import_entries = []  # list of (lib_ordinal_1based, "_sym")
        self.got_syms = {}        # sym_name -> vmaddr of GOT slot

        self.got_count = 0
        for dylib_path, syms in imports:
            self.dylibs.append(dylib_path)
            lib_ord = len(self.dylibs)  # 1-based ordinal
            for sym in syms:
                sym_c = "_" + sym               # always: the C function _exit is the symbol __exit, "_exit" would be exit()
                slot_va = data_vmaddr + self.got_count * 8
                self.got_syms[sym] = slot_va
                self.import_entries.append((lib_ord, sym_c))
                self.got_count += 1

        # __got must fit inside the first 16 KiB page of __DATA (<= 2048 imports)
        assert self.got_count * 8 <= PAGE_SIZE, "Too many imports for single-page GOT"
        self.got_size = self.got_count * 8

        # Build chained pointer words for __got
        self.got_raw = bytearray(self.got_size)
        for i in range(self.got_count):
            next_stride = 2 if (i + 1 < self.got_count) else 0
            # dyld_chained_ptr_64_bind: bit63=1, bits[62:51]=next, bits[23:0]=ordinal
            word = (1 << 63) | (next_stride << 51) | i
            struct.pack_into("<Q", self.got_raw, i * 8, word)

        self.data_off_in_seg = align_up(self.got_size, 16)
        self.data_raw = bytearray()
        self.syms = {}       # name -> vmaddr
        self.bss_start = 0   # offset within __DATA segment
        self.bss_cur = 0     # offset within __DATA segment

    def _align_data(self, n):
        rem = len(self.data_raw) % n
        if rem:
            self.data_raw.extend(b"\x00" * (n - rem))

    def add_bytes(self, name, raw_bytes, align=4):
        self._align_data(align)
        va = self.data_vmaddr + self.data_off_in_seg + len(self.data_raw)
        self.syms[name] = va
        self.data_raw.extend(raw_bytes)
        return va

    def add_cstr(self, name, s):
        if isinstance(s, str):
            s = s.encode("utf-8")
        return self.add_bytes(name, s + b"\x00", align=4)

    def freeze_data_and_start_bss(self):
        self._align_data(16)
        self.data_size = len(self.data_raw)
        self.bss_start = self.data_off_in_seg + self.data_size
        self.bss_cur = self.bss_start

    def add_bss(self, name, size, align=16):
        self.bss_cur = align_up(self.bss_cur, align)
        va = self.data_vmaddr + self.bss_cur
        self.syms[name] = va
        self.bss_cur += size
        return va

    def finalize_segment_bytes(self):
        raw = bytearray(self.data_off_in_seg + self.data_size)
        raw[0:self.got_size] = self.got_raw
        raw[self.data_off_in_seg:self.data_off_in_seg + self.data_size] = self.data_raw
        filesize = align_up(max(len(raw), 1), PAGE_SIZE)
        raw.extend(b"\x00" * (filesize - len(raw)))
        bss_size = self.bss_cur - self.bss_start
        vmsize = align_up(max(self.bss_cur, filesize), PAGE_SIZE)
        return bytes(raw), filesize, vmsize, bss_size


def build_chained_fixups(data_fileoff, import_entries):
    """Build LC_DYLD_CHAINED_FIXUPS blob for __DATA (segment index 2)."""
    # Symbols pool starts with NUL byte so name_offset >= 1
    sym_pool = bytearray(b"\x00")
    imports_bin = bytearray()
    for lib_ord, sym_c in import_entries:
        name_off = len(sym_pool)
        sym_pool.extend(sym_c.encode("ascii") + b"\x00")
        assert 1 <= lib_ord <= 255 and name_off < (1 << 23)
        entry = (lib_ord & 0xFF) | (0 << 8) | ((name_off & 0x7FFFFF) << 9)
        imports_bin.extend(struct.pack("<I", entry))

    # dyld_chained_starts_in_image (4 segments: PAGEZERO, TEXT, DATA, LINKEDIT)
    # Header = 4 + 4*4 = 20 bytes; pad to 24 for 8-byte alignment of starts_in_segment
    starts_in_seg_rel = 24
    # dyld_chained_starts_in_segment (for __DATA, page_count=1 if imports > 0 else 0)
    if len(import_entries) > 0:
        seg_starts = struct.pack(
            "<IHHQIHH",
            24,           # size
            PAGE_SIZE,    # page_size (0x4000)
            6,            # DYLD_CHAINED_PTR_64_OFFSET
            data_fileoff, # segment_offset (from __TEXT vmaddr)
            0,            # max_valid_pointer
            1,            # page_count
            0,            # page_start[0] = 0 (offset of __got in __DATA)
        )
        starts_in_img = struct.pack("<IIIII", 4, 0, 0, starts_in_seg_rel, 0) + b"\x00\x00\x00\x00" + seg_starts
    else:
        starts_in_img = struct.pack("<IIIII", 4, 0, 0, 0, 0) + b"\x00\x00\x00\x00"

    starts_offset = 32  # after 28-byte header + 4-byte pad
    imports_offset = align_up(starts_offset + len(starts_in_img), 4)
    symbols_offset = align_up(imports_offset + len(imports_bin), 4)

    hdr = struct.pack(
        "<7I",
        0,                  # fixups_version
        starts_offset,
        imports_offset,
        symbols_offset,
        len(import_entries),
        1,                  # DYLD_CHAINED_IMPORT
        0,                  # symbols_format = uncompressed
    )

    out = bytearray(hdr)
    out.extend(b"\x00" * (starts_offset - len(out)))
    out.extend(starts_in_img)
    out.extend(b"\x00" * (imports_offset - len(out)))
    out.extend(imports_bin)
    out.extend(b"\x00" * (symbols_offset - len(out)))
    out.extend(sym_pool)
    while len(out) % 8:
        out.append(0)
    return bytes(out)


def calc_codesig_size(code_limit, ident="neon3d_m4"):
    ident_bytes = ident.encode("ascii") + b"\x00"
    n_code_slots = (code_limit + 4095) // 4096
    cd_len = 88 + len(ident_bytes) + n_code_slots * 32
    super_len = 12 + 8 + cd_len
    return align_up(super_len, 16)


def build_codesig(image_prefix, text_seg_size, ident="neon3d_m4"):
    """Build ad-hoc linker-signed SHA-256 LC_CODE_SIGNATURE SuperBlob."""
    code_limit = len(image_prefix)
    ident_bytes = ident.encode("ascii") + b"\x00"
    n_code_slots = (code_limit + 4095) // 4096
    hash_offset = 88 + len(ident_bytes)
    cd_len = hash_offset + n_code_slots * 32
    super_len = 12 + 8 + cd_len

    hashes = bytearray()
    for p in range(n_code_slots):
        chunk = image_prefix[p * 4096 : min((p + 1) * 4096, code_limit)]
        hashes.extend(hashlib.sha256(chunk).digest())

    cd_hdr = struct.pack(
        ">9I4B4I4Q",
        0xFADE0C02,          # CSMAGIC_CODEDIRECTORY
        cd_len,              # length
        0x00020400,          # version (CS_SUPPORTSEXECSEG)
        0x00020002,          # flags (CS_ADHOC | CS_LINKER_SIGNED)
        hash_offset,         # hashOffset
        88,                  # identOffset
        0,                   # nSpecialSlots
        n_code_slots,        # nCodeSlots
        code_limit,          # codeLimit
        32,                  # hashSize (SHA-256)
        2,                   # hashType (CS_HASHTYPE_SHA256)
        0,                   # platform
        12,                  # pageSize (log2(4096))
        0,                   # spare2
        0,                   # scatterOffset
        0,                   # teamOffset
        0,                   # spare3
        0,                   # codeLimit64
        0,                   # execSegBase
        text_seg_size,       # execSegLimit
        1,                   # execSegFlags (CS_EXECSEG_MAIN_BINARY)
    )
    super_hdr = struct.pack(
        ">3I2I",
        0xFADE0CC0,          # CSMAGIC_EMBEDDED_SIGNATURE
        super_len,           # length
        1,                   # count
        0,                   # CSSLOT_CODEDIRECTORY
        20,                  # offset of CodeDirectory
    )
    blob = bytearray(super_hdr + cd_hdr + ident_bytes + hashes)
    while len(blob) % 16:
        blob.append(0)
    return bytes(blob)


def emit_macho_binary(
    text_bytes,
    text_sec_off,
    entry_fileoff,
    data_builder,
    ident="neon3d_m4",
    stack_size=0x800000,
):
    """
    Assemble a complete, directly executable, ad-hoc signed ARM64 Mach-O 64-bit binary.

    Parameters:
      text_bytes:    bytes of __text section (placed at file offset `text_sec_off`)
      text_sec_off:  file offset of __text inside __TEXT (must be >= header+cmds, e.g. 0x1000)
      entry_fileoff: file offset of entry point function (passed to LC_MAIN)
      data_builder:  frozen MachODataBuilder built at data_vmaddr = TEXT_VMADDR + text_seg_size
      ident:         code signing identifier string
      stack_size:    main thread stack size in bytes (default 8 MiB)
    """
    text_sec_size = len(text_bytes)
    text_seg_size = align_up(text_sec_off + text_sec_size, PAGE_SIZE)
    data_vmaddr = TEXT_VMADDR + text_seg_size
    assert data_builder.data_vmaddr == data_vmaddr, (
        f"data_vmaddr mismatch: builder={data_builder.data_vmaddr:#x} vs actual={data_vmaddr:#x}"
    )

    data_raw, data_filesize, data_vmsize, bss_size = data_builder.finalize_segment_bytes()
    data_fileoff = text_seg_size
    linkedit_fileoff = data_fileoff + data_filesize
    linkedit_vmaddr = data_vmaddr + data_vmsize

    # Build __LINKEDIT payload before LC_CODE_SIGNATURE
    chained_fixups = build_chained_fixups(data_fileoff, data_builder.import_entries)
    exports_trie = b"\x00\x00\x00\x00\x00\x00\x00\x00"  # empty trie (8B aligned)
    strtab = b"\x00\x00\x00\x00\x00\x00\x00\x00"

    fixups_off = linkedit_fileoff
    exports_off = fixups_off + len(chained_fixups)
    symoff = exports_off + len(exports_trie)
    stroff = symoff
    pre_sig_linkedit = chained_fixups + exports_trie + strtab
    codesig_off = align_up(linkedit_fileoff + len(pre_sig_linkedit), 16)
    pre_sig_pad = codesig_off - (linkedit_fileoff + len(pre_sig_linkedit))
    codesig_size = calc_codesig_size(codesig_off, ident=ident)

    linkedit_filesize = (codesig_off - linkedit_fileoff) + codesig_size
    linkedit_vmsize = align_up(linkedit_filesize, PAGE_SIZE)

    # Deterministic 16-byte UUID from code + data
    uuid_bytes = hashlib.sha256(text_bytes + data_raw).digest()[:16]

    # Build load commands
    cmds = []

    # 1. __PAGEZERO
    cmds.append(struct.pack(
        "<II16sQQQQIIII",
        LC_SEGMENT_64, 72, pad16_name("__PAGEZERO"),
        0, TEXT_VMADDR, 0, 0, 0, 0, 0, 0,
    ))

    # 2. __TEXT + __text
    text_sect = struct.pack(
        "<16s16sQQIIIIIIII",
        pad16_name("__text"), pad16_name("__TEXT"),
        TEXT_VMADDR + text_sec_off, text_sec_size, text_sec_off,
        4, 0, 0, S_ATTR_PURE_INSTRUCTIONS | S_ATTR_SOME_INSTRUCTIONS, 0, 0, 0,
    )
    cmds.append(struct.pack(
        "<II16sQQQQIIII",
        LC_SEGMENT_64, 72 + 80, pad16_name("__TEXT"),
        TEXT_VMADDR, text_seg_size, 0, text_seg_size,
        VM_PROT_READ | VM_PROT_EXEC, VM_PROT_READ | VM_PROT_EXEC, 1, 0,
    ) + text_sect)

    # 3. __DATA + (__got, __data, __bss)
    data_sects = []
    if data_builder.got_size > 0:
        data_sects.append(struct.pack(
            "<16s16sQQIIIIIIII",
            pad16_name("__got"), pad16_name("__DATA"),
            data_vmaddr, data_builder.got_size, data_fileoff,
            3, 0, 0, S_NON_LAZY_SYMBOL_POINTERS, 0, 0, 0,
        ))
    if data_builder.data_size > 0:
        data_sects.append(struct.pack(
            "<16s16sQQIIIIIIII",
            pad16_name("__data"), pad16_name("__DATA"),
            data_vmaddr + data_builder.data_off_in_seg,
            data_builder.data_size,
            data_fileoff + data_builder.data_off_in_seg,
            4, 0, 0, S_REGULAR, 0, 0, 0,
        ))
    if bss_size > 0:
        data_sects.append(struct.pack(
            "<16s16sQQIIIIIIII",
            pad16_name("__bss"), pad16_name("__DATA"),
            data_vmaddr + data_builder.bss_start,
            bss_size, 0,
            4, 0, 0, S_ZEROFILL, 0, 0, 0,
        ))
    cmds.append(struct.pack(
        "<II16sQQQQIIII",
        LC_SEGMENT_64, 72 + 80 * len(data_sects), pad16_name("__DATA"),
        data_vmaddr, data_vmsize, data_fileoff, data_filesize,
        VM_PROT_READ | VM_PROT_WRITE, VM_PROT_READ | VM_PROT_WRITE,
        len(data_sects), 0,
    ) + b"".join(data_sects))

    # 4. __LINKEDIT
    cmds.append(struct.pack(
        "<II16sQQQQIIII",
        LC_SEGMENT_64, 72, pad16_name("__LINKEDIT"),
        linkedit_vmaddr, linkedit_vmsize, linkedit_fileoff, linkedit_filesize,
        VM_PROT_READ, VM_PROT_READ, 0, 0,
    ))

    # 5. LC_DYLD_CHAINED_FIXUPS & LC_DYLD_EXPORTS_TRIE
    cmds.append(struct.pack("<IIII", LC_DYLD_CHAINED_FIXUPS, 16, fixups_off, len(chained_fixups)))
    cmds.append(struct.pack("<IIII", LC_DYLD_EXPORTS_TRIE, 16, exports_off, len(exports_trie)))

    # 6. LC_SYMTAB & LC_DYSYMTAB
    cmds.append(struct.pack("<6I", LC_SYMTAB, 24, symoff, 0, stroff, len(strtab)))
    cmds.append(struct.pack("<20I", LC_DYSYMTAB, 80, *([0] * 18)))

    # 7. LC_LOAD_DYLINKER (/usr/lib/dyld)
    dylinker = b"/usr/lib/dyld\x00"
    dl_cmdsize = align_up(12 + len(dylinker), 8)
    cmds.append(struct.pack("<III", LC_LOAD_DYLINKER, dl_cmdsize, 12) + dylinker + b"\x00" * (dl_cmdsize - 12 - len(dylinker)))

    # 8. LC_UUID, LC_BUILD_VERSION (macOS 14.0), LC_SOURCE_VERSION, LC_MAIN
    cmds.append(struct.pack("<II", LC_UUID, 24) + uuid_bytes)
    cmds.append(struct.pack("<6I", LC_BUILD_VERSION, 24, 1, 0x000E0000, 0x000E0000, 0))
    cmds.append(struct.pack("<IIQ", LC_SOURCE_VERSION, 16, 0))
    cmds.append(struct.pack("<IIQQ", LC_MAIN, 24, entry_fileoff, stack_size))

    # 9. LC_LOAD_DYLIB (ordinal 1..N)
    for dylib in data_builder.dylibs:
        db = dylib.encode("ascii") + b"\x00"
        cs = align_up(24 + len(db), 8)
        cmds.append(struct.pack("<6I", LC_LOAD_DYLIB, cs, 24, 2, 0x00010000, 0x00010000) + db + b"\x00" * (cs - 24 - len(db)))

    # 10. LC_CODE_SIGNATURE (always last)
    cmds.append(struct.pack("<IIII", LC_CODE_SIGNATURE, 16, codesig_off, codesig_size))

    cmds_blob = b"".join(cmds)
    mach_hdr = struct.pack(
        "<8I",
        MH_MAGIC_64, CPU_TYPE_ARM64, CPU_SUBTYPE_ARM64_ALL,
        MH_EXECUTE, len(cmds), len(cmds_blob), MH_FLAGS, 0,
    )
    hdr_total = len(mach_hdr) + len(cmds_blob)
    assert hdr_total <= text_sec_off, f"Mach-O headers ({hdr_total}) exceed text_sec_off ({text_sec_off})"

    # Assemble everything up to codesig_off
    img = bytearray(codesig_off)
    img[0:len(mach_hdr)] = mach_hdr
    img[len(mach_hdr):hdr_total] = cmds_blob
    img[text_sec_off:text_sec_off + text_sec_size] = text_bytes
    img[data_fileoff:data_fileoff + data_filesize] = data_raw
    img[linkedit_fileoff:linkedit_fileoff + len(pre_sig_linkedit)] = pre_sig_linkedit
    assert pre_sig_pad >= 0

    # Sign the image prefix and append LC_CODE_SIGNATURE
    sig = build_codesig(bytes(img), text_seg_size, ident=ident)
    assert len(sig) == codesig_size, f"sig size mismatch: {len(sig)} vs {codesig_size}"
    return bytes(img) + sig


def _self_test_smoke(out_path):
    """Emit a tiny 32 KiB ARM64 Mach-O binary that prints a line via write(1, msg, len) and exits 0."""
    TEXT_OFF = 0x1000
    DATA_VMADDR = TEXT_VMADDR + PAGE_SIZE

    db = MachODataBuilder(DATA_VMADDR, [(DYLIB_SYSTEM, ["write", "exit"])])
    msg = b"NEON-3D pure-zerolang Mach-O ARM64 smoke OK!\n"
    msg_va = db.add_bytes("msg", msg, align=4)
    db.freeze_data_and_start_bss()

    def adrp(rd, pc_va, target_va):
        diff = (target_va >> 12) - (pc_va >> 12)
        return 0x90000000 | ((diff & 3) << 29) | (((diff >> 2) & 0x7FFFF) << 5) | rd

    def add_lo12(rd, rn, target_va):
        return 0x91000000 | ((target_va & 0xFFF) << 10) | (rn << 5) | rd

    def ldr_lo12(rt, rn, target_va):
        lo = target_va & 0xFFF
        assert lo % 8 == 0
        return 0xF9400000 | ((lo // 8) << 10) | (rn << 5) | rt

    code = bytearray()
    def emit(w):
        code.extend(struct.pack("<I", w))
    def pc():
        return TEXT_VMADDR + TEXT_OFF + len(code)

    # stp x29, x30, [sp, #-16]!; mov x29, sp
    emit(0xA9BF7BFD)
    emit(0x910003FD)
    # write(1, msg, len(msg))
    emit(0xD2800020)                       # mov x0, #1
    emit(adrp(1, pc(), msg_va))            # adrp x1, msg
    emit(add_lo12(1, 1, msg_va))           # add x1, x1, lo12(msg)
    emit(0xD2800002 | (len(msg) << 5))     # mov x2, #len(msg)
    w_got = db.got_syms["write"]
    emit(adrp(16, pc(), w_got))
    emit(ldr_lo12(16, 16, w_got))
    emit(0xD63F0200)                       # blr x16
    # return 0 from LC_MAIN (or call exit(0))
    emit(0xD2800000)                       # mov x0, #0
    e_got = db.got_syms["exit"]
    emit(adrp(16, pc(), e_got))
    emit(ldr_lo12(16, 16, e_got))
    emit(0xD63F0200)                       # blr x16

    macho = emit_macho_binary(bytes(code), TEXT_OFF, TEXT_OFF, db, ident="m4_smoke_hello")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(macho)
    os.chmod(out_path, 0o755)
    print(f"Wrote Mach-O ARM64 smoke test: {out_path} ({len(macho)} bytes)")


if __name__ == "__main__":
    out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "build", "m4_smoke_hello")
    _self_test_smoke(out)
