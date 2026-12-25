#!/usr/bin/env python3
"""
Pure-zerolang AArch64 Native Lua JIT Compiler + Register Bytecode VM ("NLUA" v1/v2) for neon-3d.
Emitted directly into src/aarch64/neon3d_m1_obj.hex via A64HexBuilder (zero C/asm/libc/LLVM/GC).

Architecture (Section 52 — Native AArch64 Lua JIT):
  - On load_lua (and live F5 hot-reload!), compiles .nlua bytecode directly into executable AArch64
    machine code inside a 256 KiB mmap(PROT_READ|PROT_WRITE|PROT_EXEC) JIT buffer and flushes
    hardware I-cache via EL0 DC CVAU + DSB ISH + IC IVAU + DSB ISH + ISB!
  - Hardware Register Allocation: Lua local registers R[0..11] live directly in hardware FP registers
    s16..s27 (R[12..63] seamlessly backed by [x23 + r*4]) -> ZERO memory loads/stores in hot loops!
  - Emits 1-instruction FADD/FSUB/FMUL/FDIV/FMADD/FMSUB/FNEG/FABS/FRINTM/FMIN/FMAX/FMOV,
    2-instruction auto-fused Compare+Branch (EQ/NE/LT/LE + JZ/JNZ), 3-instruction OP_FORLOOP
    (fadd + fcmp + b.le), zero-dispatch direct BLR to sys_0..sys_58, and native hardware BL/RET!
  - Keeps full v1/v2 bytecode interpreter as an automatic fallback if mmap(RWX) is unavailable.

Arena Layout (inside 1536 MiB virtual arena, 0x55380000..0x55400000):
  OFF_LUA_RAW    = 0x55380000  (256 KiB) Loaded .nlua binary ("NLUA" header + u32 code[] + f32 consts[])
  OFF_LUA_VM     = 0x553C0000  (256 KiB) L1d-hot VM + JIT metadata:
    +0x00000: LUA_GLOBALS    (256 x f32 = 1 KiB)
    +0x00400: LUA_LIGHT_OV   (20 x 48B = 960 B) Lua dynamic light overrides
    +0x00800: LUA_HELPER_TBL (104 x 8B = 832 B): runtime 64-bit addresses of sys_0..N, fast_sincos, rand, tramps
    +0x01400: LUA_REGS       (1024 x f32 = 4 KiB) sliding call-frame register window
    +0x02400: LUA_CALLSTK    (64 x 16B = 1 KiB) interpreter call stack
    +0x02A00: LUA_META       (128 B): code_ptr, const_ptr, n_code, pcs, prng, jit_buf, jit_ok, jit_bytes
    +0x02C00: LUA_BEAMS      (32 x 48B = 1.5 KiB) volumetric light emitters
    +0x10000: LUA_ARRAYS     (32 x 256 x f32 = 32 KiB) zero-GC flat Lua arrays (one slot per ECS entity!)
    +0x18000: LUA_JIT_MAP    (16384 x 4B = 64 KiB): bytecode pc -> byte offset inside LM_JIT_BUF
    +0x28000: LUA_JIT_FIXUPS (6144 x 16B = 96 KiB): pass-2 branch/call fixup table
  OFF_FX         = 0x55400000  (64 KiB) per-frame world-space FX queue written by fx.add / fx.decal:
    +0x0000: u32 count | +0x0040: 1023 x 64B records (see FX_* offsets)
"""

from emit_cloth import OFF_CLOTH_CTL, CC_WX, CC_WZ
from emit_ecs_jolt import (
    OFF_ECS_HDR, OFF_ECS_COMP, OFF_ECS_RAW, EH_N_ENT, EH_GRAV_Y,
    ECS_MASK, ECS_POS, ECS_ROT, ECS_PREV_POS, ECS_PREV_ROT, ECS_VEL, ECS_ANGVEL,
    ECS_HALFEXT, ECS_AABB_MIN, ECS_AABB_MAX, ECS_ROT_MAT, ECS_PREV_MAT,
    ECS_IMPACT, ECS_INERTIA, ECS_MATERIAL, ECS_SLEEP, ECS_MOVED
)
from emit_audio_engine import OFF_AUDIO_STATE, AS_CMD_HEAD, AS_CMD_TAIL, AS_CMD_RING, AS_MANUAL, AS_DUCK_MASTER, AS_DUCK_MUSIC

OFF_LUA_RAW    = 0x55380000
OFF_LUA_VM     = 0x553C0000

LUA_GLOBALS    = 0x0000
LUA_LIGHT_OV   = 0x0400  # 20 x 48B = 960 B
LUA_HELPER_TBL = 0x0800  # 104 x 8B = 832 B (sys_0..N_SYS-1, then HLP_*)
LUA_REGS       = 0x1400
LUA_CALLSTK    = 0x2400
LUA_META       = 0x2A00
LUA_BEAMS      = 0x2C00  # 32 x 48B: x,y,z,reach, r,g,b,cone, half_len (volumetric emitters, light.beam)
LUA_MAX_BEAMS  = 32
LUA_JIT_FIXUPS = 0x28000 # 6144 x 16B = 96 KiB
LUA_ARRAYS     = 0x10000 # 32 x 256 x f32 = 32 KiB
LUA_JIT_MAP    = 0x18000 # 16384 x 4B = 64 KiB
LUA_MAX_PARAMS = 16      # parameters of one Lua function (loaded by lua_jit_call_tramp)
LUA_MAX_CODE   = 16378   # bytecode instructions (LUA_JIT_MAP capacity)
LUA_MAX_LIGHTS = 20

# Per-frame FX queue (Lua -> renderer). 64B records; positions are world space.
OFF_FX         = 0x55400000
FX_MAX         = 1023
FX_KIND        = 0       # u32: 0 additive streak, 1 alpha streak/puff, 2 surface decal
FX_KIND_DECAL  = 2
FX_KIND_MARK   = 5       # bullet mark with relief (scripts/emit_decals.py): P1 = normal, rgb = tangent, soft = tile
FX_KIND_SHOCK  = 4       # refracting shell: P0 = centre, radius = front radius, r = thickness (m), alpha = strength 0..1
FX_P0          = 4       # f32[3] segment start (decal: centre)
FX_P1          = 16      # f32[3] segment end   (decal: surface normal)
FX_RADIUS      = 28      # f32 world radius
FX_RGB         = 32      # f32[3] display-space colour 0..1
FX_ALPHA       = 44      # f32 peak opacity
FX_SOFT        = 48      # f32 edge softness 0 (hard disc) .. 1 (gaussian-like)

N_SYS          = 67

LM_CODE_PTR    = LUA_META + 0x00  # u64
LM_CONST_PTR   = LUA_META + 0x08  # u64
LM_N_CODE      = LUA_META + 0x10  # u32
LM_PC_INIT     = LUA_META + 0x14  # u32
LM_PC_UPDATE   = LUA_META + 0x18  # u32
LM_PC_HIT      = LUA_META + 0x1C  # u32
LM_PC_KEY      = LUA_META + 0x20  # u32
LM_PRNG        = LUA_META + 0x24  # u32
LM_PC_MBTN     = LUA_META + 0x28  # u32
LM_JIT_BUF     = LUA_META + 0x30  # u64 (1 MiB mmap RWX executable buffer)
LM_JIT_OK      = LUA_META + 0x38  # u32 (1 = native AArch64 JIT active!)
LM_JIT_BYTES   = LUA_META + 0x3C  # u32

HLP_SINCOS     = N_SYS + 0
HLP_RAND       = N_SYS + 1
HLP_SYS_TRAMP  = N_SYS + 2
HLP_CALL_TRAMP = N_SYS + 3
assert LUA_HELPER_TBL + (N_SYS + 4) * 8 <= LUA_REGS


def emit_lua_vm_subsystem(b, st_ldr, st_str, st_ldr_s, st_str_s, ST):
    """Emit pure-zerolang AArch64 Native Lua JIT Compiler + Fallback Interpreter + 34 Engine APIs."""
    ST_LUA_PTR     = ST["ST_LUA_PTR"]
    ST_LUA_ON      = ST["ST_LUA_ON"]
    ST_HUD_SCORE   = ST["ST_HUD_SCORE"]
    ST_HUD_COMBO   = ST["ST_HUD_COMBO"]
    ST_HUD_MODE    = ST["ST_HUD_MODE"]
    ST_LAST_FPS    = ST["ST_LAST_FPS"]
    ST_LAST_MS     = ST["ST_LAST_MS"]
    ST_LAST_HIT_ID = ST["ST_LAST_HIT_ID"]
    ST_PLR_X       = ST["ST_PLR_X"]
    ST_PLR_Y       = ST["ST_PLR_Y"]
    ST_PLR_Z       = ST["ST_PLR_Z"]
    ST_PLR_VY      = ST["ST_PLR_VY"]
    ST_PLR_GND     = ST["ST_PLR_GND"]
    ST_CAM_YAW     = ST["ST_CAM_YAW"]
    ST_CAM_PITCH   = ST["ST_CAM_PITCH"]
    ST_MUZZLE_T    = ST["ST_MUZZLE_T"]
    ST_MUZZLE_MAX  = ST["ST_MUZZLE_MAX"]
    ST_ACTION_CLIP = ST["ST_ACTION_CLIP"]
    ST_ACTION_T    = ST["ST_ACTION_T"]
    ST_SKEL_CLIP   = ST["ST_SKEL_CLIP"]
    ST_KEY_MASK    = ST["ST_KEY_MASK"]
    ST_HIT_SPARK_T = ST["ST_HIT_SPARK_T"]
    ST_HIT_X       = ST["ST_HIT_X"]
    ST_HIT_Y       = ST["ST_HIT_Y"]
    ST_HIT_Z       = ST["ST_HIT_Z"]
    ST_LUA_DT, ST_NUM_LIGHTS = ST["ST_LUA_DT"], ST["ST_NUM_LIGHTS"]
    ST_HUD_TIME, ST_HUD_MAG, ST_HUD_RES = ST["ST_HUD_TIME"], ST["ST_HUD_MAG"], ST["ST_HUD_RES"]
    ST_HUD_STATS_ON, ST_HUD_RELOAD = ST["ST_HUD_STATS_ON"], ST["ST_HUD_RELOAD"]
    ST_VM_ON, ST_VM_DIRTY, ST_VM_M, ST_FPS_ZOOM = ST["ST_VM_ON"], ST["ST_VM_DIRTY"], ST["ST_VM_M"], ST["ST_FPS_ZOOM"]
    ST_XH_ALPHA, ST_XH_GAP = ST["ST_XH_ALPHA"], ST["ST_XH_GAP"]
    ST_DOF_LUA, ST_DOF_ON, ST_DOF_FOCUS = ST["ST_DOF_LUA"], ST["ST_DOF_ON"], ST["ST_DOF_FOCUS"]
    ST_HUD_HIT_A, ST_HUD_HIT_K = ST["ST_HUD_HIT_A"], ST["ST_HUD_HIT_K"]

    def add_comp_ptr(xd, comp_off, x_eid, sh=4):
        b.mov_imm64(16, OFF_ECS_COMP + comp_off)
        b.add_reg(xd, 19, 16)
        if sh: b.add_reg(xd, xd, x_eid, lsl=sh)
        else:  b.add_reg(xd, xd, x_eid)

    def ldr_vreg(sd, r_idx):
        b.add_reg(16, 23, r_idx, lsl=2); b.ldr_s(sd, 16, 0)
    def str_vreg(sd, r_idx):
        b.add_reg(16, 23, r_idx, lsl=2); b.str_s(sd, 16, 0)

    # =========================================================================
    # 1) load_lua: Load (or live F5 hot-reload!) --lua <path.nlua>, JIT-compile to native AArch64, run on_init()
    # =========================================================================
    b.label("load_lua")
    b.stp_pre(29, 30, 31, -16)
    b.stp_pre(20, 21, 31, -16)

    st_ldr(1, ST_LUA_PTR)
    b.cbz(1, "llua_ret")

    # openat(AT_FDCWD=-100, path, O_RDONLY=0, 0)
    b.movn(0, 99); b.movz(2, 0); b.movz(3, 0); b.movz(8, 56); b.svc(0)
    b.cmp_imm(0, 0); b.bcc("lt", "die_asset_open")
    b.mov(10, 0)
    b.mov_imm64(11, OFF_LUA_RAW); b.add_reg(11, 19, 11)
    b.mov(0, 10); b.mov(1, 11); b.mov_imm64(2, 256*1024); b.movz(8, 63); b.svc(0)
    b.mov(12, 0)
    b.mov(0, 10); b.movz(8, 57); b.svc(0)
    b.cmp_imm(12, 64); b.bcc("lt", "llua_ret")

    # Verify magic == "NLUA" (0x41554C4E)
    b.ldr_u(0, 11, 0, w=True)
    b.mov_imm32(1, 0x41554C4E)
    b.cmp_reg(0, 1, w=True); b.bcc("ne", "llua_ret")

    # Preserve existing LM_JIT_BUF across live F5 hot-reload!
    b.mov_imm64(20, OFF_LUA_VM); b.add_reg(20, 19, 20)
    b.ldr_u(21, 20, LM_JIT_BUF) # x21 = existing RWX JIT buffer (0 on first boot!)

    # Zero OFF_LUA_VM[0..0x2AFF] (11 KiB = 352 x 32B NEON stores)
    b.movz(0, 0, w=True); b.dup_4s(0, 0); b.dup_4s(1, 0)
    b.mov(2, 20); b.movz(3, 352, w=True)
    b.label("llua_clr")
    b.stp_q_post(0, 1, 2, 32); b.sub_imm(3, 3, 1, w=True); b.cbnz(3, "llua_clr")
    # Zero all 32 KiB of flat Lua arrays (scripts rely on zeroed tables after boot AND F5 hot-reload!)
    b.add_imm(2, 20, LUA_ARRAYS >> 12, shift12=1); b.movz(3, 1024, w=True)
    b.label("llua_clr_arr")
    b.stp_q_post(0, 1, 2, 32); b.sub_imm(3, 3, 1, w=True); b.cbnz(3, "llua_clr_arr")

    # Allocate a 1 MiB RWX JIT buffer via mmap(0, 1048576, PROT_READ|WRITE|EXEC=7, MAP_PRIVATE|ANON=0x22, -1, 0) ONCE!
    b.cbnz(21, "llua_jbuf_ok")
    b.movz(0, 0); b.mov_imm64(1, 1024 * 1024); b.movz(2, 7); b.movz(3, 0x22); b.movn(4, 0); b.movz(5, 0)
    b.movz(8, 222); b.svc(0)
    b.cmp_imm(0, 0); b.bcc("lt", "llua_jbuf_ok")
    b.mov(21, 0)
    b.label("llua_jbuf_ok")
    b.str_u(21, 20, LM_JIT_BUF)

    # Populate LUA_META from 64B header at x11
    b.add_imm(0, 11, 64)
    b.str_u(0, 20, LM_CODE_PTR)
    b.ldr_u(1, 11, 8, w=True)
    b.str_u(1, 20, LM_N_CODE, w=True)
    b.add_reg(2, 0, 1, lsl=2)
    b.str_u(2, 20, LM_CONST_PTR)
    b.ldr_u(0, 11, 20, w=True); b.str_u(0, 20, LM_PC_INIT, w=True)
    b.ldr_u(0, 11, 24, w=True); b.str_u(0, 20, LM_PC_UPDATE, w=True)
    b.ldr_u(0, 11, 28, w=True); b.str_u(0, 20, LM_PC_HIT, w=True)
    b.ldr_u(0, 11, 32, w=True); b.str_u(0, 20, LM_PC_KEY, w=True)
    b.ldr_u(0, 11, 36, w=True); b.str_u(0, 20, LM_PC_MBTN, w=True)
    b.mov_imm32(0, 0x1337BEEF); b.str_u(0, 20, LM_PRNG, w=True)

    # Populate LUA_HELPER_TBL with exact runtime 64-bit addresses for zero-dispatch JIT BLR!
    b.movz(1, LUA_HELPER_TBL); b.add_reg(1, 20, 1)
    for sid in range(N_SYS):
        b.adr(0, f"sys_{sid}"); b.str_u(0, 1, sid * 8)
    b.adr(0, "fast_sincos");        b.str_u(0, 1, HLP_SINCOS * 8)
    b.adr(0, "lua_jit_rand");       b.str_u(0, 1, HLP_RAND * 8)
    b.adr(0, "lua_jit_sys_tramp");  b.str_u(0, 1, HLP_SYS_TRAMP * 8)
    b.adr(0, "lua_jit_call_tramp"); b.str_u(0, 1, HLP_CALL_TRAMP * 8)

    b.movz(0, 1, w=True); st_str(0, ST_LUA_ON, w=True)

    # Compile .nlua bytecode -> native AArch64 machine code in LM_JIT_BUF (< 40 us!)
    b.bl("lua_jit_compile")

    # Execute top-level script body (pc = 0) + on_init() directly via Native JIT (or fallback VM)!
    b.movz(0, 0, w=True); b.bl("lua_run_pc")
    b.ldr_u(0, 20, LM_PC_INIT, w=True)
    b.movn(1, 0, w=True); b.cmp_reg(0, 1, w=True); b.bcc("eq", "llua_ret")
    b.bl("lua_run_pc")

    b.label("llua_ret")
    b.ldp_post(20, 21, 31, 16)
    b.ldp_post(29, 30, 31, 16); b.ret()

    # =========================================================================
    # 2) Callback Entrypoints: lua_call_update, lua_call_hit, lua_call_key, lua_call_mouse_btn
    #    Dispatch through lua_run_pc -> Native AArch64 JIT (with automatic VM fallback)!
    # =========================================================================
    b.label("lua_call_update")
    b.stp_pre(29, 30, 31, -16)
    st_ldr(2, ST_LUA_ON, w=True); b.cbz(2, "lcu_ret")
    b.mov_imm64(10, OFF_FX); b.add_reg(10, 19, 10); b.str_u(31, 10, 0, w=True) # new frame -> empty FX queue
    b.mov_imm64(10, OFF_LUA_VM); b.add_reg(10, 19, 10)
    b.ldr_u(0, 10, LM_PC_UPDATE, w=True)
    b.movn(1, 0, w=True); b.cmp_reg(0, 1, w=True); b.bcc("eq", "lcu_ret")
    b.movz(11, LUA_REGS); b.add_reg(11, 10, 11)
    b.str_s(0, 11, 0); b.str_s(1, 11, 4)
    st_str_s(0, ST_LUA_DT)
    b.bl("lua_run_pc")
    b.label("lcu_ret")
    b.ldp_post(29, 30, 31, 16); b.ret()

    b.label("lua_call_hit")
    b.stp_pre(29, 30, 31, -16)
    st_ldr(2, ST_LUA_ON, w=True); b.cbz(2, "lch_ret")
    b.mov_imm64(10, OFF_LUA_VM); b.add_reg(10, 19, 10)
    b.ldr_u(3, 10, LM_PC_HIT, w=True)
    b.movn(1, 0, w=True); b.cmp_reg(3, 1, w=True); b.bcc("eq", "lch_ret")
    add_comp_ptr(4, ECS_MASK, 0, sh=3)
    b.ldr_u(4, 4, 0, w=True); b.lsr_imm(4, 4, 4, w=True); b.movz(5, 1, w=True); b.and_reg(4, 4, 5, w=True)
    b.movz(11, LUA_REGS); b.add_reg(11, 10, 11)
    b.scvtf_s_w(5, 0); b.str_s(5, 11, 0)
    b.str_s(0, 11, 4); b.str_s(1, 11, 8); b.str_s(2, 11, 12)
    b.scvtf_s_w(5, 4); b.str_s(5, 11, 16)
    b.mov(0, 3); b.bl("lua_run_pc")
    b.label("lch_ret")
    b.ldp_post(29, 30, 31, 16); b.ret()

    b.label("lua_call_key")
    b.stp_pre(29, 30, 31, -16)
    st_ldr(2, ST_LUA_ON, w=True); b.cbz(2, "lck_ret")
    b.mov_imm64(10, OFF_LUA_VM); b.add_reg(10, 19, 10)
    b.ldr_u(3, 10, LM_PC_KEY, w=True)
    b.movn(1, 0, w=True); b.cmp_reg(3, 1, w=True); b.bcc("eq", "lck_ret")
    b.movz(11, LUA_REGS); b.add_reg(11, 10, 11)
    b.scvtf_s_w(0, 0); b.str_s(0, 11, 0)
    b.mov(0, 3); b.bl("lua_run_pc")
    b.label("lck_ret")
    b.ldp_post(29, 30, 31, 16); b.ret()

    b.label("lua_call_mouse_btn")
    b.stp_pre(29, 30, 31, -16)
    st_ldr(2, ST_LUA_ON, w=True); b.cbz(2, "lcmb_ret")
    b.mov_imm64(10, OFF_LUA_VM); b.add_reg(10, 19, 10)
    b.ldr_u(3, 10, LM_PC_MBTN, w=True)
    b.movn(4, 0, w=True); b.cmp_reg(3, 4, w=True); b.bcc("eq", "lcmb_ret")
    b.movz(11, LUA_REGS); b.add_reg(11, 10, 11)
    b.scvtf_s_w(0, 0); b.str_s(0, 11, 0)
    b.scvtf_s_w(1, 1); b.str_s(1, 11, 4)
    b.mov(0, 3); b.bl("lua_run_pc")
    b.label("lcmb_ret")
    b.ldp_post(29, 30, 31, 16); b.ret()

    # =========================================================================
    # 2b) lua_run_pc(w0 = start_pc): Executes JIT-compiled native AArch64 directly (or VM fallback!)
    #     Hardware FP Register Window: R[0..23] live directly in s8..s31 (24 live FP registers!),
    #     x24 permanently pinned to LUA_ARRAYS (x20 + 0x10000) for 0-overhead array indexing!
    # =========================================================================
    b.label("lua_run_pc")
    b.mov_imm64(10, OFF_LUA_VM); b.add_reg(10, 19, 10)
    b.ldr_u(11, 10, LM_JIT_OK, w=True)
    b.cbz(11, "lua_vm_exec") # automatic fallback if RWX mmap was denied!
    b.stp_pre(29, 30, 31, -16)
    b.stp_pre(20, 21, 31, -16)
    b.stp_pre(22, 23, 31, -16)
    b.stp_pre(24, 25, 31, -16)
    b.stp_pre(26, 28, 31, -16)
    b.sub_imm(31, 31, 96)
    for k in range(12):
        b.stp_s(8 + 2 * k, 9 + 2 * k, 31, k * 8)

    b.mov(20, 10)                                # x20 = OFF_LUA_VM
    b.ldr_u(21, 20, LM_CONST_PTR)                # x21 = K[0..]
    b.movz(23, LUA_REGS); b.add_reg(23, 20, 23)  # x23 = R[0..] frame base
    b.add_imm(24, 20, LUA_ARRAYS >> 12, shift12=1) # x24 = LUA_ARRAYS base (pinned!)
    # Load callback args R[0..5] directly into hardware FP registers s8..s13!
    for k in range(3):
        b.ldp_s(8 + 2 * k, 9 + 2 * k, 23, k * 8)
    # Compute target native address = LM_JIT_BUF + LUA_JIT_MAP[start_pc]!
    b.mov_imm32(1, LUA_JIT_MAP); b.add_reg(1, 20, 1)
    b.ldr_w_lsl2(2, 1, 0)                        # w2 = byte offset in JIT buffer
    b.ldr_u(16, 20, LM_JIT_BUF)
    b.add_reg(16, 16, 2)
    b.blr(16)                                    # RUN NATIVE AARCH64 COMPILED LUA!!

    for k in range(12):
        b.ldp_s(8 + 2 * k, 9 + 2 * k, 31, k * 8)
    b.add_imm(31, 31, 96)
    b.ldp_post(26, 28, 31, 16)
    b.ldp_post(24, 25, 31, 16)
    b.ldp_post(22, 23, 31, 16)
    b.ldp_post(20, 21, 31, 16)
    b.ldp_post(29, 30, 31, 16); b.ret()

    # =========================================================================
    # 2c) Tiny JIT Runtime Helpers (called via BLR from JIT buffer — keeps JIT code ultra-compact!)
    # =========================================================================
    # lua_jit_rand: xorshift32 -> s0 (preserves x19..x28, s8..s31!)
    b.label("lua_jit_rand")
    b.ldr_u(0, 20, LM_PRNG, w=True)
    b.lsl_imm(1, 0, 13, w=True); b.eor_reg(0, 0, 1, w=True)
    b.lsr_imm(1, 0, 17, w=True); b.eor_reg(0, 0, 1, w=True)
    b.lsl_imm(1, 0, 5, w=True);  b.eor_reg(0, 0, 1, w=True)
    b.str_u(0, 20, LM_PRNG, w=True)
    b.lsr_imm(0, 0, 8, w=True); b.scvtf_s_w(0, 0)
    b.load_f32(1, 1.0 / 16777216.0, tmp_w=1); b.fmul(0, 0, 1)
    b.ret()

    # lua_jit_sys_tramp(w12 = A*4, x16 = &sys_<id>):
    #   Saves s8..s31 on stack, syncs R[0..23] -> [x23], invokes sys_<id> directly (ZERO dispatch!),
    #   restores s8..s31 & x24 = LUA_ARRAYS!
    b.label("lua_jit_sys_tramp")
    b.stp_pre(29, 30, 31, -16)
    b.sub_imm(31, 31, 96)
    for k in range(12):
        b.stp_s(8 + 2 * k, 9 + 2 * k, 31, k * 8)
    for k in range(12):
        b.stp_s(8 + 2 * k, 9 + 2 * k, 23, k * 8)
    b.add_reg(12, 23, 12) # x12 = &R[A]
    b.mov(24, 20)         # x24 = OFF_LUA_VM (expected by sys_24/25)
    b.bl("lua_sys_invoke")
    b.add_imm(24, 20, LUA_ARRAYS >> 12, shift12=1) # restore pinned LUA_ARRAYS base!
    for k in range(12):
        b.ldp_s(8 + 2 * k, 9 + 2 * k, 31, k * 8)
    b.add_imm(31, 31, 96)
    b.ldp_post(29, 30, 31, 16); b.ret()

    # lua_sys_invoke(x16 = &sys_<id>): tail-calls sys_<id>; sys_ret pops (x29,x30) & returns cleanly!
    b.label("lua_sys_invoke")
    b.stp_pre(29, 30, 31, -16)
    b.br(16)

    # lua_jit_call_tramp(w12 = A*4, x16 = native_callee_addr):
    #   Saves caller s8..s31 on [sp] (100% safe across nested/recursive calls & SYS!), syncs caller
    #   R[0..23] -> [x23] for arg passing, shifts x23 += A*4, loads callee R[0..15] -> s8..s23,
    #   BLR native_callee (returns in s0!), restores x23 & caller s8..s31 from [sp]!
    b.label("lua_jit_call_tramp")
    b.stp_pre(29, 30, 31, -16)
    b.stp_pre(12, 23, 31, -16)
    b.sub_imm(31, 31, 96)
    for k in range(12):
        b.stp_s(8 + 2 * k, 9 + 2 * k, 31, k * 8)
    for k in range(12):
        b.stp_s(8 + 2 * k, 9 + 2 * k, 23, k * 8)
    b.add_reg(23, 23, 12)
    for k in range(LUA_MAX_PARAMS // 2):
        b.ldp_s(8 + 2 * k, 9 + 2 * k, 23, k * 8) # callee parameters (the compiler refuses functions with more)
    b.blr(16)
    for k in range(12):
        b.ldp_s(8 + 2 * k, 9 + 2 * k, 31, k * 8)
    b.add_imm(31, 31, 96)
    b.ldp_post(12, 23, 31, 16)
    b.ldp_post(29, 30, 31, 16); b.ret()

    # =========================================================================
    # 3) PURE-ZEROLANG NATIVE AARCH64 LUA JIT COMPILER: lua_jit_compile()
    #    Compiles NLUA bytecode (0..n_code-1) -> native AArch64 in LM_JIT_BUF (2-pass + I-cache flush!)
    #    Register conventions inside compiler:
    #      x20 = OFF_LUA_VM | x21 = LM_JIT_BUF | x22 = jit_off (bytes) | x23 = LM_CODE_PTR
    #      x24 = n_code     | x25 = pc         | x26 = fixup_cnt       | x28 = LUA_JIT_MAP
    #      w11=op, w12=A, w13=B, w14=C, w15=Bx (u16)
    # =========================================================================
    b.label("lua_jit_compile")
    b.stp_pre(29, 30, 31, -16)
    b.stp_pre(20, 21, 31, -16)
    b.stp_pre(22, 23, 31, -16)
    b.stp_pre(24, 25, 31, -16)
    b.stp_pre(26, 28, 31, -16)

    b.mov_imm64(20, OFF_LUA_VM); b.add_reg(20, 19, 20)
    b.str_u(31, 20, LM_JIT_OK, w=True)
    b.ldr_u(21, 20, LM_JIT_BUF)
    b.cbz(21, "ljc_fail")
    b.ldr_u(23, 20, LM_CODE_PTR)
    b.ldr_u(24, 20, LM_N_CODE, w=True)
    b.movz(0, LUA_MAX_CODE, w=True); b.cmp_reg(24, 0, w=True); b.bcc("hi", "ljc_fail")
    b.movz(22, 0) # jit_off = 0
    b.movz(25, 0) # pc = 0
    b.movz(26, 0) # fixup_cnt = 0
    b.mov_imm32(28, LUA_JIT_MAP); b.add_reg(28, 20, 28)

    # Local compiler helper generators (emit AArch64 instructions that emit AArch64 instructions!)
    def j_emit(w_reg):
        b.str_reg(w_reg, 21, 22, w=True); b.add_imm(22, 22, 4)

    def j_emit_imm(word32, tmp=0):
        b.mov_imm32(tmp, word32); j_emit(tmp)

    def j_add_fixup(w_tgt_pc, kind, cond_reg=None, cond_imm=0):
        """Record fixup at current x22: {jit_off, target_pc, kind(0=B,1=B.cc,2=ADR_x16), cond}. Clobbers x0,x1."""
        b.mov_imm32(0, LUA_JIT_FIXUPS); b.add_reg(0, 20, 0); b.add_reg(0, 0, 26, lsl=4)
        b.str_u(22, 0, 0, w=True)
        b.str_u(w_tgt_pc, 0, 4, w=True)
        b.movz(1, kind, w=True); b.str_u(1, 0, 8, w=True)
        if cond_reg is not None:
            b.str_u(cond_reg, 0, 12, w=True)
        else:
            b.movz(1, cond_imm, w=True); b.str_u(1, 0, 12, w=True)
        b.add_imm(26, 26, 1)
        j_emit_imm(0xD503201F, 1) # placeholder NOP patched in Pass 2!

    # Runtime JIT helpers (called via bl inside lua_jit_compile -> tiny, zero code bloat!):
    #   lj_src(w0 = lua_reg, w1 = scratch_s) -> w0 = hw_s_reg (16+r if r<12 else emits ldr s<scratch>, [x23, #r*4])
    #   lj_dst(w0 = lua_reg, w1 = scratch_s) -> w0 = hw_s_reg (16+r if r<12 else scratch_s)
    #   lj_spill(w0 = lua_reg, w1 = scratch_s) -> if r>=12 emits str s<scratch>, [x23, #r*4]
    #   lj_sbx(w0 = u16 Bx) -> w0 = target_pc = pc_next + sBx (where x25 is ALREADY pc_next!)
    b.b("ljc_pass1")

    b.label("lj_src")
    b.cmp_imm(0, 24, w=True); b.bcc("hs", "lj_src_mem")
    b.add_imm(0, 0, 8, w=True); b.ret()
    b.label("lj_src_mem")
    # ldr s<w1>, [x23, #(w0*4)] = 0xBD4002E0 | (w0 << 10) | w1
    b.mov_imm32(2, 0xBD4002E0); b.orr_reg(2, 2, 0, lsl=10, w=True); b.orr_reg(2, 2, 1, w=True)
    j_emit(2)
    b.mov(0, 1, w=True); b.ret()

    b.label("lj_dst")
    b.cmp_imm(0, 24, w=True); b.bcc("hs", "lj_dst_mem")
    b.add_imm(0, 0, 8, w=True); b.ret()
    b.label("lj_dst_mem")
    b.mov(0, 1, w=True); b.ret()

    b.label("lj_spill")
    b.cmp_imm(0, 24, w=True); b.bcc("lo", "lj_sp_ret")
    # str s<w1>, [x23, #(w0*4)] = 0xBD0002E0 | (w0 << 10) | w1
    b.mov_imm32(2, 0xBD0002E0); b.orr_reg(2, 2, 0, lsl=10, w=True); b.orr_reg(2, 2, 1, w=True)
    j_emit(2)
    b.label("lj_sp_ret"); b.ret()

    b.label("lj_sbx")
    # w0 = u16 sBx -> w0 = w25 + sign_extend(sBx)
    b.sxth(0, 0)
    b.add_reg(0, 25, 0, w=True)
    b.ret()

    # Emit 3-reg FP op: base_word | (sM << 16) | (sN << 5) | sD  (w0=base_word, w12=A, w13=B, w14=C)
    b.label("lj_fp3")
    b.stp_pre(29, 30, 31, -16)
    b.mov(7, 0, w=True) # w7 = opcode base word
    b.mov(0, 13, w=True); b.movz(1, 0, w=True); b.bl("lj_src"); b.mov(4, 0, w=True) # sN
    b.mov(0, 14, w=True); b.movz(1, 1, w=True); b.bl("lj_src"); b.mov(5, 0, w=True) # sM
    b.mov(0, 12, w=True); b.movz(1, 2, w=True); b.bl("lj_dst"); b.mov(6, 0, w=True) # sD
    b.orr_reg(7, 7, 5, lsl=16, w=True); b.orr_reg(7, 7, 4, lsl=5, w=True); b.orr_reg(7, 7, 6, w=True)
    j_emit(7)
    b.mov(0, 12, w=True); b.movz(1, 2, w=True); b.bl("lj_spill")
    b.ldp_post(29, 30, 31, 16); b.ret()

    # Emit 2-reg FP op: base_word | (sN << 5) | sD (w0=base_word, w12=A, w13=B)
    b.label("lj_fp2")
    b.stp_pre(29, 30, 31, -16)
    b.mov(7, 0, w=True)
    b.mov(0, 13, w=True); b.movz(1, 0, w=True); b.bl("lj_src"); b.mov(4, 0, w=True)
    b.mov(0, 12, w=True); b.movz(1, 1, w=True); b.bl("lj_dst"); b.mov(6, 0, w=True)
    b.orr_reg(7, 7, 4, lsl=5, w=True); b.orr_reg(7, 7, 6, w=True)
    j_emit(7)
    b.mov(0, 12, w=True); b.movz(1, 1, w=True); b.bl("lj_spill")
    b.ldp_post(29, 30, 31, 16); b.ret()

    # --- PASS 1: Compile every bytecode instruction pc = 0..n_code-1 ---
    b.label("ljc_pass1")
    b.cmp_reg(25, 24); b.bcc("hs", "ljc_pass2")
    # Safety check: keep jit_off < 248 KiB
    b.mov_imm32(0, 248 * 1024); b.cmp_reg(22, 0); b.bcc("hs", "ljc_fail")
    b.cmp_imm(26, 3064); b.bcc("hs", "ljc_fail") # fixup table capacity
    # Record LUA_JIT_MAP[pc] = jit_off
    b.str_w_lsl2(22, 28, 25)
    # Fetch bytecode word w10 = code[pc++]
    b.ldr_w_lsl2(10, 23, 25)
    b.add_imm(25, 25, 1)
    b.movz(0, 255, w=True)
    b.and_reg(11, 10, 0, w=True)                   # w11 = op
    b.lsr_imm(12, 10, 8, w=True); b.and_reg(12, 12, 0, w=True) # w12 = A
    b.lsr_imm(15, 10, 16, w=True)                  # w15 = u16 Bx
    b.and_reg(13, 15, 0, w=True)                   # w13 = B
    b.lsr_imm(14, 10, 24, w=True)                  # w14 = C

    # Dispatch compiler handler by op (0x00..0x1B)
    for opc, lbl in (
        (0x00, "ljc_pass1"),
        (0x01, "jc_loadk"),  (0x02, "jc_mov"),    (0x03, "jc_getg"),   (0x04, "jc_setg"),
        (0x05, "jc_getarr"), (0x06, "jc_setarr"), (0x07, "jc_add"),    (0x08, "jc_sub"),
        (0x09, "jc_mul"),    (0x0A, "jc_div"),    (0x0B, "jc_mod"),    (0x0C, "jc_neg"),
        (0x0D, "jc_not"),    (0x0E, "jc_cmp"),    (0x0F, "jc_cmp"),    (0x10, "jc_cmp"),
        (0x11, "jc_cmp"),    (0x12, "jc_jmp"),    (0x13, "jc_jz"),     (0x14, "jc_jnz"),
        (0x15, "jc_call"),   (0x16, "jc_ret"),    (0x17, "jc_math"),   (0x18, "jc_sys"),
        (0x19, "jc_fmadd"),  (0x1A, "jc_fmsub"),  (0x1B, "jc_forloop"),
    ):
        b.cmp_imm(11, opc, w=True); b.bcc("eq", lbl)
    b.b("ljc_pass1")

    # 0x01 LOADK A, Bx: ldr sD, [x21, #Bx*4] (1 insn!)
    b.label("jc_loadk")
    b.mov(0, 12, w=True); b.movz(1, 0, w=True); b.bl("lj_dst"); b.mov(4, 0, w=True)
    b.mov_imm32(2, 0xBD4002A0); b.orr_reg(2, 2, 15, lsl=10, w=True); b.orr_reg(2, 2, 4, w=True)
    j_emit(2)
    b.mov(0, 12, w=True); b.movz(1, 0, w=True); b.bl("lj_spill"); b.b("ljc_pass1")

    # 0x02 MOV A, B: fmov sD, sN (1 insn!)
    b.label("jc_mov")
    b.mov_imm32(0, 0x1E204000); b.bl("lj_fp2"); b.b("ljc_pass1")

    # 0x03 GETG A, g: ldr sD, [x20, #(g&255)*4] (1 insn!)
    b.label("jc_getg")
    b.movz(0, 255, w=True); b.and_reg(15, 15, 0, w=True)
    b.mov(0, 12, w=True); b.movz(1, 0, w=True); b.bl("lj_dst"); b.mov(4, 0, w=True)
    b.mov_imm32(2, 0xBD400280); b.orr_reg(2, 2, 15, lsl=10, w=True); b.orr_reg(2, 2, 4, w=True)
    j_emit(2)
    b.mov(0, 12, w=True); b.movz(1, 0, w=True); b.bl("lj_spill"); b.b("ljc_pass1")

    # 0x04 SETG A, g: str sS, [x20, #(g&255)*4] (1 insn!)
    b.label("jc_setg")
    b.movz(0, 255, w=True); b.and_reg(15, 15, 0, w=True)
    b.mov(0, 12, w=True); b.movz(1, 0, w=True); b.bl("lj_src"); b.mov(4, 0, w=True)
    b.mov_imm32(2, 0xBD000280); b.orr_reg(2, 2, 15, lsl=10, w=True); b.orr_reg(2, 2, 4, w=True)
    j_emit(2); b.b("ljc_pass1")

    # 0x05 GETARR A, B, C: fcvtzs w0, sB; and w0,w0,#255; [add w0,w0,#C*256]; ldr sA,[x24,x0,lsl#2] (3-4 insns!)
    b.label("jc_getarr")
    b.mov(0, 13, w=True); b.movz(1, 0, w=True); b.bl("lj_src"); b.mov(4, 0, w=True)
    b.mov_imm32(2, 0x1E380000); b.orr_reg(2, 2, 4, lsl=5, w=True); j_emit(2) # fcvtzs w0, sB
    j_emit_imm(0x12001C00, 2) # and w0, w0, #0xff
    b.movz(3, 15, w=True); b.and_reg(3, 14, 3, w=True); b.cbz(3, "jga_lo") # add w0, w0, #(C & 15) * 256
    b.lsl_imm(3, 3, 8, w=True); b.mov_imm32(2, 0x11000000); b.orr_reg(2, 2, 3, lsl=10, w=True); j_emit(2)
    b.label("jga_lo")
    b.cmp_imm(14, 16, w=True); b.bcc("lo", "jga_noc")
    j_emit_imm(0x11400400, 2) # add w0, w0, #1, lsl #12 (arrays 16..31)
    b.label("jga_noc")
    b.mov(0, 12, w=True); b.movz(1, 0, w=True); b.bl("lj_dst"); b.mov(4, 0, w=True)
    b.mov_imm32(2, 0xBC607B00); b.orr_reg(2, 2, 4, w=True); j_emit(2) # ldr sA, [x24, x0, lsl #2]
    b.mov(0, 12, w=True); b.movz(1, 0, w=True); b.bl("lj_spill"); b.b("ljc_pass1")

    # 0x06 SETARR A(idx), B(val), C(arr_id)
    b.label("jc_setarr")
    b.mov(0, 12, w=True); b.movz(1, 0, w=True); b.bl("lj_src"); b.mov(4, 0, w=True) # s_idx
    b.mov(0, 13, w=True); b.movz(1, 1, w=True); b.bl("lj_src"); b.mov(5, 0, w=True) # s_val
    b.mov_imm32(2, 0x1E380000); b.orr_reg(2, 2, 4, lsl=5, w=True); j_emit(2)
    j_emit_imm(0x12001C00, 2)
    b.movz(3, 15, w=True); b.and_reg(3, 14, 3, w=True); b.cbz(3, "jsa_lo") # add w0, w0, #(C & 15) * 256
    b.lsl_imm(3, 3, 8, w=True); b.mov_imm32(2, 0x11000000); b.orr_reg(2, 2, 3, lsl=10, w=True); j_emit(2)
    b.label("jsa_lo")
    b.cmp_imm(14, 16, w=True); b.bcc("lo", "jsa_noc")
    j_emit_imm(0x11400400, 2) # add w0, w0, #1, lsl #12 (arrays 16..31)
    b.label("jsa_noc")
    b.mov_imm32(2, 0xBC207B00); b.orr_reg(2, 2, 5, w=True); j_emit(2) # str sB, [x24, x0, lsl #2]
    b.b("ljc_pass1")

    # 0x07..0x0A ADD / SUB / MUL / DIV (1 native AArch64 instruction each!)
    b.label("jc_add"); b.mov_imm32(0, 0x1E202800); b.bl("lj_fp3"); b.b("ljc_pass1")
    b.label("jc_sub"); b.mov_imm32(0, 0x1E203800); b.bl("lj_fp3"); b.b("ljc_pass1")
    b.label("jc_mul"); b.mov_imm32(0, 0x1E200800); b.bl("lj_fp3"); b.b("ljc_pass1")
    b.label("jc_div"); b.mov_imm32(0, 0x1E201800); b.bl("lj_fp3"); b.b("ljc_pass1")

    # 0x19 FMADD A, B, C: sA = sB*sC + sA (1 single hardware FMADD!)
    b.label("jc_fmadd")
    b.mov_imm32(7, 0x1F000000); b.b("jc_fma_go")
    # 0x1A FMSUB A, B, C: sA = sA - sB*sC (1 single hardware FMSUB!)
    b.label("jc_fmsub")
    b.mov_imm32(7, 0x1F008000)
    b.label("jc_fma_go")
    b.mov(0, 13, w=True); b.movz(1, 0, w=True); b.bl("lj_src"); b.mov(4, 0, w=True) # sB
    b.mov(0, 14, w=True); b.movz(1, 1, w=True); b.bl("lj_src"); b.mov(5, 0, w=True) # sC
    b.mov(0, 12, w=True); b.movz(1, 2, w=True); b.bl("lj_src"); b.mov(6, 0, w=True) # sA (also dst!)
    b.orr_reg(7, 7, 5, lsl=16, w=True); b.orr_reg(7, 7, 6, lsl=10, w=True)
    b.orr_reg(7, 7, 4, lsl=5, w=True);  b.orr_reg(7, 7, 6, w=True)
    j_emit(7)
    b.mov(0, 12, w=True); b.movz(1, 2, w=True); b.bl("lj_spill"); b.b("ljc_pass1")

    # 0x0B MOD A, B, C: fdiv s2, sB, sC; frintm s2, s2; fmsub sA, s2, sC, sB (3 insns!)
    b.label("jc_mod")
    b.mov(0, 13, w=True); b.movz(1, 0, w=True); b.bl("lj_src"); b.mov(4, 0, w=True) # sB
    b.mov(0, 14, w=True); b.movz(1, 1, w=True); b.bl("lj_src"); b.mov(5, 0, w=True) # sC
    b.mov(0, 12, w=True); b.movz(1, 3, w=True); b.bl("lj_dst"); b.mov(6, 0, w=True) # sA
    b.mov_imm32(2, 0x1E201802); b.orr_reg(2, 2, 5, lsl=16, w=True); b.orr_reg(2, 2, 4, lsl=5, w=True); j_emit(2) # fdiv s2,sB,sC
    j_emit_imm(0x1E254042, 2) # frintm s2, s2
    b.mov_imm32(2, 0x1F008040); b.orr_reg(2, 2, 5, lsl=16, w=True); b.orr_reg(2, 2, 4, lsl=10, w=True); b.orr_reg(2, 2, 6, w=True); j_emit(2)
    b.mov(0, 12, w=True); b.movz(1, 3, w=True); b.bl("lj_spill"); b.b("ljc_pass1")

    # 0x0C NEG A, B (1 insn!)
    b.label("jc_neg"); b.mov_imm32(0, 0x1E214000); b.bl("lj_fp2"); b.b("ljc_pass1")

    # 0x0D NOT A, B: fcmp sB, #0.0; fmov s0, #1.0; fmov s1, wzr; fcsel sA, s0, s1, eq
    b.label("jc_not")
    b.mov(0, 13, w=True); b.movz(1, 2, w=True); b.bl("lj_src"); b.mov(4, 0, w=True)
    b.mov(0, 12, w=True); b.movz(1, 2, w=True); b.bl("lj_dst"); b.mov(6, 0, w=True)
    b.mov_imm32(2, 0x1E202008); b.orr_reg(2, 2, 4, lsl=5, w=True); j_emit(2)
    j_emit_imm(0x1E2E1000, 2); j_emit_imm(0x1E2703E1, 2)
    b.mov_imm32(2, 0x1E210C00); b.orr_reg(2, 2, 6, w=True); j_emit(2) # fcsel sA, s0, s1, eq (cc=0)
    b.mov(0, 12, w=True); b.movz(1, 2, w=True); b.bl("lj_spill"); b.b("ljc_pass1")

    # 0x0E..0x11 EQ/NE/LT/LE + JIT AUTO-FUSION WITH FOLLOWING JZ/JNZ (2 insns: fcmp + b.cc!)
    b.label("jc_cmp")
    # Map opcode (0x0E=EQ, 0x0F=NE, 0x10=LT, 0x11=LE) -> AArch64 true cond (0=eq, 1=ne, 11=lt, 13=le) in w8!
    b.movz(8, 0, w=True)
    b.cmp_imm(11, 0x0F, w=True); b.bcc("ne", "jcc_1"); b.movz(8, 1, w=True)
    b.label("jcc_1")
    b.cmp_imm(11, 0x10, w=True); b.bcc("ne", "jcc_2"); b.movz(8, 11, w=True)
    b.label("jcc_2")
    b.cmp_imm(11, 0x11, w=True); b.bcc("ne", "jcc_3"); b.movz(8, 13, w=True)
    b.label("jcc_3")
    # Emit fcmp sB, sC first (used by BOTH fused & non-fused!)
    b.mov(0, 13, w=True); b.movz(1, 0, w=True); b.bl("lj_src"); b.mov(4, 0, w=True)
    b.mov(0, 14, w=True); b.movz(1, 1, w=True); b.bl("lj_src"); b.mov(5, 0, w=True)
    b.mov_imm32(2, 0x1E202000); b.orr_reg(2, 2, 5, lsl=16, w=True); b.orr_reg(2, 2, 4, lsl=5, w=True); j_emit(2)

    # Check if next instruction (code[pc]) is JZ(0x13)/JNZ(0x14) testing the EXACT same reg A (w12)
    # AND target instruction does NOT test A (guards Lua `and`/`or` short-circuiting!)
    b.cmp_reg(25, 24); b.bcc("hs", "jcc_nofuse")
    b.ldr_w_lsl2(3, 23, 25) # w3 = next bytecode word
    b.movz(0, 255, w=True); b.and_reg(4, 3, 0, w=True) # next_op
    b.lsr_imm(5, 3, 8, w=True); b.and_reg(5, 5, 0, w=True) # next_A
    b.cmp_reg(5, 12, w=True); b.bcc("ne", "jcc_nofuse")
    b.cmp_imm(4, 0x13, w=True); b.bcc("eq", "jcc_chk_tgt")
    b.cmp_imm(4, 0x14, w=True); b.bcc("ne", "jcc_nofuse")
    b.label("jcc_chk_tgt")
    # Compute target_pc = (pc + 1) + sBx(w3); check code[target_pc] is not JZ/JNZ on w12!
    b.lsr_imm(6, 3, 16, w=True); b.sxth(6, 6); b.add_imm(7, 25, 1, w=True); b.add_reg(6, 7, 6, w=True) # w6 = tgt_pc
    b.cmp_reg(6, 24, w=True); b.bcc("hs", "jcc_fuse_go")
    b.ldr_w_lsl2(7, 23, 6)
    b.movz(0, 255, w=True); b.and_reg(9, 7, 0, w=True)
    b.cmp_imm(9, 0x13, w=True); b.bcc("eq", "jcc_chk_ta")
    b.cmp_imm(9, 0x14, w=True); b.bcc("ne", "jcc_fuse_go")
    b.label("jcc_chk_ta")
    b.lsr_imm(9, 7, 8, w=True); b.and_reg(9, 9, 0, w=True)
    b.cmp_reg(9, 12, w=True); b.bcc("eq", "jcc_nofuse") # short-circuit `and`/`or` -> materialize!

    b.label("jcc_fuse_go")
    # FUSED COMPARE + BRANCH! Record LUA_JIT_MAP[pc] = jit_off, advance pc past JZ/JNZ!
    b.str_w_lsl2(22, 28, 25)
    b.add_imm(25, 25, 1)
    # If JZ (0x13), invert condition (w8 ^= 1 -> eq<->ne, lt<->ge, le<->gt)! If JNZ (0x14), keep w8!
    b.cmp_imm(4, 0x13, w=True); b.bcc("ne", "jcc_emit_br")
    b.movz(0, 1, w=True); b.eor_reg(8, 8, 0, w=True)
    b.label("jcc_emit_br")
    j_add_fixup(6, 1, cond_reg=8) # B.<w8> target_pc!
    b.b("ljc_pass1")

    b.label("jcc_nofuse")
    b.mov(0, 12, w=True); b.movz(1, 2, w=True); b.bl("lj_dst"); b.mov(6, 0, w=True)
    j_emit_imm(0x1E2E1000, 2); j_emit_imm(0x1E2703E1, 2)
    b.mov_imm32(2, 0x1E210C00); b.orr_reg(2, 2, 8, lsl=12, w=True); b.orr_reg(2, 2, 6, w=True); j_emit(2)
    b.mov(0, 12, w=True); b.movz(1, 2, w=True); b.bl("lj_spill"); b.b("ljc_pass1")

    # 0x12 JMP sBx: b target_pc (1 insn!)
    b.label("jc_jmp")
    b.mov(0, 15, w=True); b.bl("lj_sbx"); b.mov(6, 0, w=True)
    j_add_fixup(6, 0)
    b.b("ljc_pass1")

    # 0x13 JZ A, sBx / 0x14 JNZ A, sBx: fcmp sA, #0.0; b.eq/ne target_pc (2 insns!)
    b.label("jc_jz");  b.movz(8, 0, w=True); b.b("jc_jcond")
    b.label("jc_jnz"); b.movz(8, 1, w=True)
    b.label("jc_jcond")
    b.mov(0, 12, w=True); b.movz(1, 0, w=True); b.bl("lj_src"); b.mov(4, 0, w=True)
    b.mov_imm32(2, 0x1E202008); b.orr_reg(2, 2, 4, lsl=5, w=True); j_emit(2)
    b.mov(0, 15, w=True); b.bl("lj_sbx"); b.mov(6, 0, w=True)
    j_add_fixup(6, 1, cond_reg=8)
    b.b("ljc_pass1")

    # 0x1B FORLOOP A, sBx: s(A) += s(A+2); fcmp s(A), s(A+1); b.le body_pc (3 NATIVE INSNS!)
    b.label("jc_forloop")
    b.mov(0, 12, w=True); b.movz(1, 0, w=True); b.bl("lj_src"); b.mov(4, 0, w=True) # s_var
    b.add_imm(0, 12, 1, w=True); b.movz(1, 1, w=True); b.bl("lj_src"); b.mov(5, 0, w=True) # s_stop
    b.add_imm(0, 12, 2, w=True); b.movz(1, 2, w=True); b.bl("lj_src"); b.mov(6, 0, w=True) # s_step
    # fadd s_var, s_var, s_step
    b.mov_imm32(2, 0x1E202800); b.orr_reg(2, 2, 6, lsl=16, w=True); b.orr_reg(2, 2, 4, lsl=5, w=True); b.orr_reg(2, 2, 4, w=True); j_emit(2)
    b.mov(0, 12, w=True); b.movz(1, 0, w=True); b.bl("lj_spill")
    # fcmp s_var, s_stop; b.le body_pc (cond=13)
    b.mov_imm32(2, 0x1E202000); b.orr_reg(2, 2, 5, lsl=16, w=True); b.orr_reg(2, 2, 4, lsl=5, w=True); j_emit(2)
    b.mov(0, 15, w=True); b.bl("lj_sbx"); b.mov(6, 0, w=True)
    j_add_fixup(6, 1, cond_imm=13)
    b.b("ljc_pass1")

    # 0x15 CALL A, target_pc: native hardware call via lua_jit_call_tramp!
    b.label("jc_call")
    j_emit_imm(0xA9BF7BFD, 2) # stp x29, x30, [sp, #-16]!
    # movz w12, #(A*4)
    b.lsl_imm(3, 12, 2, w=True); b.mov_imm32(2, 0x5280000C); b.orr_reg(2, 2, 3, lsl=5, w=True); j_emit(2)
    # adr x16, target_jit_pc (patched in Pass 2 as fixup kind=2!)
    j_add_fixup(15, 2)
    # ldr x17, [x20, #(LUA_HELPER_TBL + HLP_CALL_TRAMP*8)]; blr x17
    off_ct = (LUA_HELPER_TBL + HLP_CALL_TRAMP * 8) // 8
    j_emit_imm(0xF9400291 | (off_ct << 10), 2)
    j_emit_imm(0xD63F0220, 2) # blr x17
    j_emit_imm(0xA8C17BFD, 2) # ldp x29, x30, [sp], #16
    # Store return value s0 into R[A]!
    b.cmp_imm(12, 24, w=True); b.bcc("hs", "jcall_sp")
    b.add_imm(4, 12, 8, w=True); b.mov_imm32(2, 0x1E204000); b.orr_reg(2, 2, 4, w=True); j_emit(2) # fmov s(8+A), s0
    b.b("ljc_pass1")
    b.label("jcall_sp")
    b.mov_imm32(2, 0xBD0002E0); b.orr_reg(2, 2, 12, lsl=10, w=True); j_emit(2) # str s0, [x23, #A*4]
    b.b("ljc_pass1")

    # 0x16 RET A: fmov s0, sA; ret (1-2 insns!)
    b.label("jc_ret")
    b.mov(0, 12, w=True); b.movz(1, 0, w=True); b.bl("lj_src"); b.mov(4, 0, w=True)
    b.cbz(4, "jret_ok")
    b.mov_imm32(2, 0x1E204000); b.orr_reg(2, 2, 4, lsl=5, w=True); j_emit(2) # fmov s0, sA
    b.label("jret_ok")
    j_emit_imm(0xD65F03C0, 2) # ret
    b.b("ljc_pass1")

    # 0x17 MATH A, B, fn (0=sin, 1=cos, 2=sqrt, 3=abs, 4=floor, 5=min, 6=max, 7=random)
    b.label("jc_math")
    b.cmp_imm(14, 3, w=True); b.bcc("ne", "jm_4")
    b.mov_imm32(0, 0x1E20C000); b.bl("lj_fp2"); b.b("ljc_pass1") # fabs (1 insn!)
    b.label("jm_4")
    b.cmp_imm(14, 4, w=True); b.bcc("ne", "jm_2")
    b.mov_imm32(0, 0x1E254000); b.bl("lj_fp2"); b.b("ljc_pass1") # frintm (1 insn!)
    b.label("jm_2")
    b.cmp_imm(14, 2, w=True); b.bcc("ne", "jm_5")
    # sqrt: fmov s1, wzr; fmax s0, sB, s1; fsqrt sA, s0 (3 insns!)
    b.mov(0, 13, w=True); b.movz(1, 0, w=True); b.bl("lj_src"); b.mov(4, 0, w=True)
    b.mov(0, 12, w=True); b.movz(1, 0, w=True); b.bl("lj_dst"); b.mov(6, 0, w=True)
    j_emit_imm(0x1E2703E1, 2) # fmov s1, wzr
    b.mov_imm32(2, 0x1E214800); b.orr_reg(2, 2, 4, lsl=5, w=True); j_emit(2) # fmax s0, sB, s1
    b.mov_imm32(2, 0x1E21C000); b.orr_reg(2, 2, 6, w=True); j_emit(2)        # fsqrt sA, s0
    b.mov(0, 12, w=True); b.movz(1, 0, w=True); b.bl("lj_spill"); b.b("ljc_pass1")
    b.label("jm_5")
    b.cmp_imm(14, 5, w=True); b.bcc("ne", "jm_6")
    b.add_imm(14, 13, 1, w=True); b.mov_imm32(0, 0x1E205800); b.bl("lj_fp3"); b.b("ljc_pass1") # fmin (1 insn!)
    b.label("jm_6")
    b.cmp_imm(14, 6, w=True); b.bcc("ne", "jm_7")
    b.add_imm(14, 13, 1, w=True); b.mov_imm32(0, 0x1E204800); b.bl("lj_fp3"); b.b("ljc_pass1") # fmax (1 insn!)
    b.label("jm_7")
    b.cmp_imm(14, 7, w=True); b.bcc("ne", "jm_sc")
    # math.random() -> blr lua_jit_rand (preserves s16..s27, returns s0!)
    j_emit_imm(0xA9BF7BFD, 2)
    off_rn = (LUA_HELPER_TBL + HLP_RAND * 8) // 8
    j_emit_imm(0xF9400290 | (off_rn << 10), 2) # ldr x16, [x20, #off_rn*8]
    j_emit_imm(0xD63F0200, 2)                  # blr x16
    j_emit_imm(0xA8C17BFD, 2)
    b.mov(0, 12, w=True); b.movz(1, 0, w=True); b.bl("lj_dst"); b.mov(6, 0, w=True)
    b.cbz(6, "jmr_sp")
    b.mov_imm32(2, 0x1E204000); b.orr_reg(2, 2, 6, w=True); j_emit(2)
    b.label("jmr_sp")
    b.mov(0, 12, w=True); b.movz(1, 0, w=True); b.bl("lj_spill"); b.b("ljc_pass1")
    b.label("jm_sc")
    # math.sin (0) / math.cos (1): fast_sincos preserves s16..s27 (ZERO register spills!!)!
    b.mov(0, 13, w=True); b.movz(1, 0, w=True); b.bl("lj_src"); b.mov(4, 0, w=True)
    b.cbz(4, "jmsc_in0")
    b.mov_imm32(2, 0x1E204000); b.orr_reg(2, 2, 4, lsl=5, w=True); j_emit(2) # fmov s0, sB
    b.label("jmsc_in0")
    j_emit_imm(0xA9BF7BFD, 2)
    off_sc = (LUA_HELPER_TBL + HLP_SINCOS * 8) // 8
    j_emit_imm(0xF9400290 | (off_sc << 10), 2)
    j_emit_imm(0xD63F0200, 2)
    j_emit_imm(0xA8C17BFD, 2)
    # result is s0 (sin, fn==0) or s1 (cos, fn==1) -> store into R[A]!
    b.mov(0, 12, w=True); b.mov(1, 14, w=True); b.bl("lj_dst"); b.mov(6, 0, w=True)
    b.cmp_reg(6, 14, w=True); b.bcc("eq", "jmsc_sp")
    b.mov_imm32(2, 0x1E204000); b.orr_reg(2, 2, 14, lsl=5, w=True); b.orr_reg(2, 2, 6, w=True); j_emit(2)
    b.label("jmsc_sp")
    b.mov(0, 12, w=True); b.mov(1, 14, w=True); b.bl("lj_spill"); b.b("ljc_pass1")

    # 0x18 SYS A, sys_id(B), nrets(C): ZERO-DISPATCH DIRECT CALL TO sys_<id> via lua_jit_sys_tramp!
    b.label("jc_sys")
    b.cmp_imm(13, N_SYS - 1, w=True); b.bcc("hi", "ljc_pass1")
    j_emit_imm(0xA9BF7BFD, 2) # stp x29, x30, [sp, #-16]!
    b.lsl_imm(3, 12, 2, w=True); b.mov_imm32(2, 0x5280000C); b.orr_reg(2, 2, 3, lsl=5, w=True); j_emit(2) # movz w12, #(A*4)
    # ldr x16, [x20, #(LUA_HELPER_TBL + sys_id*8)]
    b.movz(3, LUA_HELPER_TBL // 8, w=True); b.add_reg(3, 3, 13, w=True)
    b.mov_imm32(2, 0xF9400290); b.orr_reg(2, 2, 3, lsl=10, w=True); j_emit(2)
    # ldr x17, [x20, #(LUA_HELPER_TBL + HLP_SYS_TRAMP*8)]; blr x17
    off_st = (LUA_HELPER_TBL + HLP_SYS_TRAMP * 8) // 8
    j_emit_imm(0xF9400291 | (off_st << 10), 2)
    j_emit_imm(0xD63F0220, 2)
    j_emit_imm(0xA8C17BFD, 2)
    # Reload return values R[A .. A+nrets-1] into hardware s8..s31 (for lanes < 24)!
    b.movz(3, 0, w=True) # k = 0..nrets-1
    b.label("jsys_rl")
    b.cmp_reg(3, 14, w=True); b.bcc("hs", "ljc_pass1")
    b.add_reg(4, 12, 3, w=True)
    b.cmp_imm(4, 24, w=True); b.bcc("hs", "jsys_rln")
    b.add_imm(5, 4, 8, w=True)
    b.mov_imm32(2, 0xBD4002E0); b.orr_reg(2, 2, 4, lsl=10, w=True); b.orr_reg(2, 2, 5, w=True); j_emit(2)
    b.label("jsys_rln")
    b.add_imm(3, 3, 1, w=True); b.b("jsys_rl")

    # --- PASS 2: Patch every B, B.cc, and ADR x16 fixup using LUA_JIT_MAP[target_pc]! ---
    b.label("ljc_pass2")
    b.str_w_lsl2(22, 28, 24) # LUA_JIT_MAP[n_code] = end_off
    j_emit_imm(0xD65F03C0, 2) # trailing safety RET
    b.mov_imm32(0, LUA_JIT_FIXUPS); b.add_reg(10, 20, 0) # x10 = fixup ptr
    b.movz(11, 0) # i = 0..fixup_cnt-1
    b.label("ljc_fx_lp")
    b.cmp_reg(11, 26); b.bcc("hs", "ljc_flush")
    b.ldr_u(0, 10, 0, w=True) # jit_off
    b.ldr_u(1, 10, 4, w=True) # target_pc
    b.ldr_u(2, 10, 8, w=True) # kind (0=B, 1=B.cc, 2=ADR x16)
    b.ldr_u(3, 10, 12, w=True)# cond
    b.ldr_w_lsl2(4, 28, 1)    # w4 = target_jit_off
    b.sub_reg(5, 4, 0, w=True)# w5 = rel_bytes (signed 32-bit)
    b.cbnz(2, "ljc_fx_k1")
    # kind 0: B imm26 = 0x14000000 | ((rel_bytes >> 2) & 0x03FFFFFF)
    b.asr_imm(5, 5, 2); b.mov_imm32(6, 0x03FFFFFF); b.and_reg(5, 5, 6, w=True)
    b.mov_imm32(6, 0x14000000); b.orr_reg(5, 5, 6, w=True)
    b.b("ljc_fx_st")
    b.label("ljc_fx_k1")
    b.cmp_imm(2, 1, w=True); b.bcc("ne", "ljc_fx_k2")
    # kind 1: B.cc imm19 = 0x54000000 | (((rel_bytes >> 2) & 0x7FFFF) << 5) | cond
    b.asr_imm(5, 5, 2); b.mov_imm32(6, 0x7FFFF); b.and_reg(5, 5, 6, w=True)
    b.mov_imm32(6, 0x54000000); b.orr_reg(5, 6, 5, lsl=5, w=True); b.orr_reg(5, 5, 3, w=True)
    b.b("ljc_fx_st")
    b.label("ljc_fx_k2")
    # kind 2: ADR x16, rel_bytes = 0x10000010 | ((rel & 3) << 29) | (((rel >> 2) & 0x7FFFF) << 5)
    b.movz(6, 3, w=True); b.and_reg(7, 5, 6, w=True)          # immlo
    b.asr_imm(5, 5, 2); b.mov_imm32(6, 0x7FFFF); b.and_reg(5, 5, 6, w=True) # immhi
    b.mov_imm32(6, 0x10000010)
    b.orr_reg(6, 6, 7, lsl=29, w=True); b.orr_reg(5, 6, 5, lsl=5, w=True)
    b.label("ljc_fx_st")
    b.str_reg(5, 21, 0, w=True)
    b.add_imm(10, 10, 16); b.add_imm(11, 11, 1); b.b("ljc_fx_lp")

    # --- AArch64 EL0 Hardware Cache Maintenance: DC CVAU -> DSB ISH -> IC IVAU -> DSB ISH -> ISB! ---
    b.label("ljc_flush")
    b.mov(0, 21); b.add_reg(1, 21, 22)
    b.label("ljc_dc_lp")
    b.dc_cvau(0); b.add_imm(0, 0, 64); b.cmp_reg(0, 1); b.bcc("lo", "ljc_dc_lp")
    b.dsb_ish()
    b.mov(0, 21)
    b.label("ljc_ic_lp")
    b.ic_ivau(0); b.add_imm(0, 0, 64); b.cmp_reg(0, 1); b.bcc("lo", "ljc_ic_lp")
    b.dsb_ish(); b.isb()

    b.str_u(22, 20, LM_JIT_BYTES, w=True)
    b.movz(0, 1, w=True); b.str_u(0, 20, LM_JIT_OK, w=True)
    b.label("ljc_fail")
    b.ldp_post(26, 28, 31, 16)
    b.ldp_post(24, 25, 31, 16)
    b.ldp_post(22, 23, 31, 16)
    b.ldp_post(20, 21, 31, 16)
    b.ldp_post(29, 30, 31, 16); b.ret()

    # =========================================================================
    # 4) Fallback Bytecode Interpreter: lua_vm_exec(w0 = start_pc) (v1 + v2 opcodes!)
    # =========================================================================
    b.label("lua_vm_exec")
    b.stp_pre(29, 30, 31, -16)
    b.stp_pre(20, 21, 31, -16)
    b.stp_pre(22, 23, 31, -16)
    b.stp_pre(24, 25, 31, -16)
    b.stp_pre(26, 28, 31, -16)

    b.mov_imm64(24, OFF_LUA_VM); b.add_reg(24, 19, 24)
    b.ldr_u(20, 24, LM_CODE_PTR)
    b.ldr_u(21, 24, LM_CONST_PTR)
    b.mov(22, 0)
    b.movz(23, LUA_REGS); b.add_reg(23, 24, 23)
    b.movz(25, 0)
    b.mov_imm32(26, 65536)
    b.ldr_u(28, 24, LM_N_CODE, w=True)

    b.label("lvm_loop")
    b.cbz(26, "lvm_exit")
    b.sub_imm(26, 26, 1)
    b.cmp_reg(22, 28); b.bcc("hs", "lvm_exit")
    b.add_reg(0, 20, 22, lsl=2)
    b.ldr_u(10, 0, 0, w=True)
    b.add_imm(22, 22, 1)

    b.movz(0, 255, w=True)
    b.and_reg(11, 10, 0, w=True)
    b.lsr_imm(12, 10, 8, w=True);  b.and_reg(12, 12, 0, w=True)
    b.lsr_imm(15, 10, 16, w=True)
    b.and_reg(13, 15, 0, w=True)
    b.lsr_imm(14, 10, 24, w=True)

    b.cmp_imm(11, 0x0E, w=True); b.bcc("hs", "lvm_hi")
    b.cmp_imm(11, 0x07, w=True); b.bcc("hs", "lvm_07_0d")
    b.cbz(11, "lvm_loop")
    b.cmp_imm(11, 0x01, w=True); b.bcc("eq", "op_loadk")
    b.cmp_imm(11, 0x02, w=True); b.bcc("eq", "op_mov")
    b.cmp_imm(11, 0x03, w=True); b.bcc("eq", "op_getg")
    b.cmp_imm(11, 0x04, w=True); b.bcc("eq", "op_setg")
    b.cmp_imm(11, 0x05, w=True); b.bcc("eq", "op_getarr")
    b.b("op_setarr")

    b.label("lvm_07_0d")
    b.cmp_imm(11, 0x07, w=True); b.bcc("eq", "op_add")
    b.cmp_imm(11, 0x08, w=True); b.bcc("eq", "op_sub")
    b.cmp_imm(11, 0x09, w=True); b.bcc("eq", "op_mul")
    b.cmp_imm(11, 0x0A, w=True); b.bcc("eq", "op_div")
    b.cmp_imm(11, 0x0B, w=True); b.bcc("eq", "op_mod")
    b.cmp_imm(11, 0x0C, w=True); b.bcc("eq", "op_neg")
    b.b("op_not")

    b.label("lvm_hi")
    b.cmp_imm(11, 0x15, w=True); b.bcc("hs", "lvm_15_1b")
    b.cmp_imm(11, 0x0E, w=True); b.bcc("eq", "op_eq")
    b.cmp_imm(11, 0x0F, w=True); b.bcc("eq", "op_ne")
    b.cmp_imm(11, 0x10, w=True); b.bcc("eq", "op_lt")
    b.cmp_imm(11, 0x11, w=True); b.bcc("eq", "op_le")
    b.cmp_imm(11, 0x12, w=True); b.bcc("eq", "op_jmp")
    b.cmp_imm(11, 0x13, w=True); b.bcc("eq", "op_jz")
    b.b("op_jnz")

    b.label("lvm_15_1b")
    b.cmp_imm(11, 0x15, w=True); b.bcc("eq", "op_call")
    b.cmp_imm(11, 0x16, w=True); b.bcc("eq", "op_ret")
    b.cmp_imm(11, 0x17, w=True); b.bcc("eq", "op_math")
    b.cmp_imm(11, 0x18, w=True); b.bcc("eq", "op_sys")
    b.cmp_imm(11, 0x19, w=True); b.bcc("eq", "op_fmadd")
    b.cmp_imm(11, 0x1A, w=True); b.bcc("eq", "op_fmsub")
    b.cmp_imm(11, 0x1B, w=True); b.bcc("eq", "op_forloop")
    b.b("lvm_loop")

    b.label("op_loadk")
    b.add_reg(0, 21, 15, lsl=2); b.ldr_s(0, 0, 0); str_vreg(0, 12); b.b("lvm_loop")
    b.label("op_mov")
    ldr_vreg(0, 13); str_vreg(0, 12); b.b("lvm_loop")
    b.label("op_getg")
    b.movz(0, 255, w=True); b.and_reg(15, 15, 0, w=True)
    b.add_reg(0, 24, 15, lsl=2); b.ldr_s(0, 0, 0); str_vreg(0, 12); b.b("lvm_loop")
    b.label("op_setg")
    b.movz(0, 255, w=True); b.and_reg(15, 15, 0, w=True)
    ldr_vreg(0, 12); b.add_reg(1, 24, 15, lsl=2); b.str_s(0, 1, 0); b.b("lvm_loop")
    b.label("op_getarr")
    ldr_vreg(0, 13); b.fcvtzs_w_s(0, 0)
    b.movz(1, 255, w=True); b.and_reg(0, 0, 1, w=True)
    b.lsl_imm(1, 14, 8, w=True); b.add_reg(0, 0, 1, w=True)
    b.add_imm(1, 24, LUA_ARRAYS >> 12, shift12=1); b.add_reg(1, 1, 0, lsl=2)
    b.ldr_s(0, 1, 0); str_vreg(0, 12); b.b("lvm_loop")
    b.label("op_setarr")
    ldr_vreg(0, 12); b.fcvtzs_w_s(0, 0)
    b.movz(1, 255, w=True); b.and_reg(0, 0, 1, w=True)
    b.lsl_imm(1, 14, 8, w=True); b.add_reg(0, 0, 1, w=True)
    ldr_vreg(0, 13)
    b.add_imm(1, 24, LUA_ARRAYS >> 12, shift12=1); b.add_reg(1, 1, 0, lsl=2)
    b.str_s(0, 1, 0); b.b("lvm_loop")
    b.label("op_add"); ldr_vreg(0, 13); ldr_vreg(1, 14); b.fadd(0, 0, 1); str_vreg(0, 12); b.b("lvm_loop")
    b.label("op_sub"); ldr_vreg(0, 13); ldr_vreg(1, 14); b.fsub(0, 0, 1); str_vreg(0, 12); b.b("lvm_loop")
    b.label("op_mul"); ldr_vreg(0, 13); ldr_vreg(1, 14); b.fmul(0, 0, 1); str_vreg(0, 12); b.b("lvm_loop")
    b.label("op_div"); ldr_vreg(0, 13); ldr_vreg(1, 14); b.fdiv(0, 0, 1); str_vreg(0, 12); b.b("lvm_loop")
    b.label("op_mod")
    ldr_vreg(0, 13); ldr_vreg(1, 14)
    b.fdiv(2, 0, 1); b.frintm(2, 2); b.fmsub(0, 2, 1, 0)
    str_vreg(0, 12); b.b("lvm_loop")
    b.label("op_fmadd")
    ldr_vreg(0, 12); ldr_vreg(1, 13); ldr_vreg(2, 14); b.fmadd(0, 1, 2, 0); str_vreg(0, 12); b.b("lvm_loop")
    b.label("op_fmsub")
    ldr_vreg(0, 12); ldr_vreg(1, 13); ldr_vreg(2, 14); b.fmsub(0, 1, 2, 0); str_vreg(0, 12); b.b("lvm_loop")
    b.label("op_forloop")
    b.add_reg(0, 23, 12, lsl=2); b.ldr_s(0, 0, 0); b.ldr_s(1, 0, 4); b.ldr_s(2, 0, 8)
    b.fadd(0, 0, 2); b.str_s(0, 0, 0)
    b.fcmp(0, 1); b.bcc("le", "op_jmp"); b.b("lvm_loop")
    b.label("op_neg"); ldr_vreg(0, 13); b.fneg(0, 0); str_vreg(0, 12); b.b("lvm_loop")
    b.label("op_not")
    ldr_vreg(0, 13); b.load_f32(1, 1.0, tmp_w=0); b.load_f32(2, 0.0, tmp_w=0)
    b.fcmp_zero(0); b.fcsel(0, 1, 2, 0); str_vreg(0, 12); b.b("lvm_loop")
    for lbl, cc in (("op_eq", 0), ("op_ne", 1), ("op_lt", 11), ("op_le", 13)):
        b.label(lbl)
        ldr_vreg(0, 13); ldr_vreg(1, 14)
        b.load_f32(2, 1.0, tmp_w=0); b.load_f32(3, 0.0, tmp_w=0)
        b.fcmp(0, 1); b.fcsel(0, 2, 3, cc); str_vreg(0, 12); b.b("lvm_loop")
    b.label("op_jmp")
    b.movz(0, 0x8000, w=True); b.and_reg(0, 15, 0, w=True); b.cbz(0, "ojmp_pos")
    b.mov_imm32(0, 0xFFFF); b.and_reg(15, 15, 0, w=True)
    b.mov_imm32(0, 65536); b.sub_reg(15, 0, 15, w=True)
    b.sub_reg(22, 22, 15); b.b("lvm_loop")
    b.label("ojmp_pos")
    b.add_reg(22, 22, 15); b.b("lvm_loop")
    b.label("op_jz");  ldr_vreg(0, 12); b.fcmp_zero(0); b.bcc("eq", "op_jmp"); b.b("lvm_loop")
    b.label("op_jnz"); ldr_vreg(0, 12); b.fcmp_zero(0); b.bcc("ne", "op_jmp"); b.b("lvm_loop")
    b.label("op_call")
    b.cmp_imm(25, 62); b.bcc("hs", "lvm_loop")
    b.movz(0, LUA_CALLSTK); b.add_reg(0, 24, 0); b.add_reg(0, 0, 25, lsl=4)
    b.str_u(22, 0, 0); b.str_u(23, 0, 8)
    b.add_imm(25, 25, 1); b.add_reg(23, 23, 12, lsl=2); b.mov(22, 15); b.b("lvm_loop")
    b.label("op_ret")
    ldr_vreg(0, 12); b.cbz(25, "lvm_exit")
    b.str_s(0, 23, 0); b.sub_imm(25, 25, 1)
    b.movz(0, LUA_CALLSTK); b.add_reg(0, 24, 0); b.add_reg(0, 0, 25, lsl=4)
    b.ldr_u(22, 0, 0); b.ldr_u(23, 0, 8); b.b("lvm_loop")

    b.label("op_math")
    b.cmp_imm(14, 0, w=True); b.bcc("ne", "om_1"); ldr_vreg(0, 13); b.bl("fast_sincos"); str_vreg(0, 12); b.b("lvm_loop")
    b.label("om_1")
    b.cmp_imm(14, 1, w=True); b.bcc("ne", "om_2"); ldr_vreg(0, 13); b.bl("fast_sincos"); str_vreg(1, 12); b.b("lvm_loop")
    b.label("om_2")
    b.cmp_imm(14, 2, w=True); b.bcc("ne", "om_3"); ldr_vreg(0, 13); b.load_f32(1, 0.0, tmp_w=0); b.fmax(0, 0, 1); b.fsqrt(0, 0); str_vreg(0, 12); b.b("lvm_loop")
    b.label("om_3")
    b.cmp_imm(14, 3, w=True); b.bcc("ne", "om_4"); ldr_vreg(0, 13); b.fabs(0, 0); str_vreg(0, 12); b.b("lvm_loop")
    b.label("om_4")
    b.cmp_imm(14, 4, w=True); b.bcc("ne", "om_5"); ldr_vreg(0, 13); b.frintm(0, 0); str_vreg(0, 12); b.b("lvm_loop")
    b.label("om_5")
    b.cmp_imm(14, 5, w=True); b.bcc("ne", "om_6"); b.add_reg(0, 23, 13, lsl=2); b.ldr_s(0, 0, 0); b.ldr_s(1, 0, 4); b.fmin(0, 0, 1); str_vreg(0, 12); b.b("lvm_loop")
    b.label("om_6")
    b.cmp_imm(14, 6, w=True); b.bcc("ne", "om_7"); b.add_reg(0, 23, 13, lsl=2); b.ldr_s(0, 0, 0); b.ldr_s(1, 0, 4); b.fmax(0, 0, 1); str_vreg(0, 12); b.b("lvm_loop")
    b.label("om_7")
    b.ldr_u(0, 24, LM_PRNG, w=True)
    b.lsl_imm(1, 0, 13, w=True); b.eor_reg(0, 0, 1, w=True)
    b.lsr_imm(1, 0, 17, w=True); b.eor_reg(0, 0, 1, w=True)
    b.lsl_imm(1, 0, 5, w=True);  b.eor_reg(0, 0, 1, w=True)
    b.str_u(0, 24, LM_PRNG, w=True)
    b.lsr_imm(0, 0, 8, w=True); b.scvtf_s_w(0, 0)
    b.load_f32(1, 1.0 / 16777216.0, tmp_w=1); b.fmul(0, 0, 1)
    str_vreg(0, 12); b.b("lvm_loop")

    # Interpreter OP_SYS calls the exact same shared sys_0..sys_58 handlers via LUA_HELPER_TBL!
    b.label("op_sys")
    b.cmp_imm(13, N_SYS - 1, w=True); b.bcc("hi", "lvm_loop")
    b.add_reg(12, 23, 12, lsl=2)
    b.movz(0, LUA_HELPER_TBL); b.add_reg(0, 24, 0); b.add_reg(0, 0, 13, lsl=3)
    b.ldr_u(16, 0, 0)
    b.bl("lua_sys_invoke")
    b.b("lvm_loop")

    b.label("lvm_exit")
    b.ldp_post(26, 28, 31, 16)
    b.ldp_post(24, 25, 31, 16)
    b.ldp_post(22, 23, 31, 16)
    b.ldp_post(20, 21, 31, 16)
    b.ldp_post(29, 30, 31, 16); b.ret()

    # =========================================================================
    # 5) 59 Shared Native Engine / ECS / Jolt Physics / FPS / Light / HUD APIs (sys_0..sys_58)
    #    Shared 100% by BOTH the Native AArch64 Lua JIT and the Fallback VM!
    #    ABI: x12 = &R[A], x19 = arena, x24 = OFF_LUA_VM, x27 = ST; exits via sys_ret!
    # =========================================================================
    def load_valid_eid(out_reg=0):
        b.ldr_s(0, 12, 0); b.fcvtzs_w_s(out_reg, 0)
        b.cmp_imm(out_reg, 0, w=True); b.bcc("lt", "sys_ret")
        b.mov_imm64(1, OFF_ECS_HDR); b.add_reg(1, 19, 1); b.ldr_u(1, 1, EH_N_ENT, w=True)
        b.cmp_reg(out_reg, 1, w=True); b.bcc("hs", "sys_ret")

    b.label("sys_ret")
    b.ldp_post(29, 30, 31, 16); b.ret()

    # 0: ecs.count() -> n_entities
    b.label("sys_0")
    b.mov_imm64(0, OFF_ECS_HDR); b.add_reg(0, 19, 0); b.ldr_u(0, 0, EH_N_ENT, w=True)
    b.scvtf_s_w(0, 0); b.str_s(0, 12, 0); b.b("sys_ret")

    # 1: ecs.get_mask(eid) -> comp_mask
    b.label("sys_1")
    load_valid_eid(0); add_comp_ptr(1, ECS_MASK, 0, sh=3); b.ldr_u(0, 1, 0, w=True)
    b.scvtf_s_w(0, 0); b.str_s(0, 12, 0); b.b("sys_ret")

    # 2: ecs.get_flags(eid) -> body_flags
    b.label("sys_2")
    load_valid_eid(0); add_comp_ptr(1, ECS_MASK, 0, sh=3); b.ldr_u(0, 1, 4, w=True)
    b.scvtf_s_w(0, 0); b.str_s(0, 12, 0); b.b("sys_ret")

    # 3: ecs.get_pos(eid) -> x, y, z
    b.label("sys_3")
    load_valid_eid(0); add_comp_ptr(1, ECS_POS, 0, sh=4)
    b.ldr_s(0, 1, 0); b.ldr_s(1, 1, 4); b.ldr_s(2, 1, 8)
    b.str_s(0, 12, 0); b.str_s(1, 12, 4); b.str_s(2, 12, 8); b.b("sys_ret")

    # 4: ecs.set_pos(eid, x, y, z) -> updates ECS_POS, shifts AABB, syncs SoA broadphase & wakes!
    b.label("sys_4")
    load_valid_eid(0)
    add_comp_ptr(1, ECS_POS, 0, sh=4)
    b.ldr_s(3, 1, 0); b.ldr_s(4, 1, 4); b.ldr_s(5, 1, 8)
    b.ldr_s(0, 12, 4); b.ldr_s(1, 12, 8); b.ldr_s(2, 12, 12)
    b.str_s(0, 1, 0); b.str_s(1, 1, 4); b.str_s(2, 1, 8)
    b.fsub(3, 0, 3); b.fsub(4, 1, 4); b.fsub(5, 2, 5)
    add_comp_ptr(1, ECS_AABB_MIN, 0, sh=4)
    b.ldr_s(6, 1, 0); b.fadd(6, 6, 3); b.str_s(6, 1, 0)
    b.ldr_s(6, 1, 4); b.fadd(6, 6, 4); b.str_s(6, 1, 4)
    b.ldr_s(6, 1, 8); b.fadd(6, 6, 5); b.str_s(6, 1, 8)
    add_comp_ptr(1, ECS_AABB_MAX, 0, sh=4)
    b.ldr_s(6, 1, 0); b.fadd(6, 6, 3); b.str_s(6, 1, 0)
    b.ldr_s(6, 1, 4); b.fadd(6, 6, 4); b.str_s(6, 1, 4)
    b.ldr_s(6, 1, 8); b.fadd(6, 6, 5); b.str_s(6, 1, 8)
    b.bl("ecs_sync_bp_aabb"); b.bl("ecs_wake_entity")
    b.b("sys_ret")

    # 5: ecs.get_vel(eid) -> vx, vy, vz
    b.label("sys_5")
    load_valid_eid(0); add_comp_ptr(1, ECS_VEL, 0, sh=4)
    b.ldr_s(0, 1, 0); b.ldr_s(1, 1, 4); b.ldr_s(2, 1, 8)
    b.str_s(0, 12, 0); b.str_s(1, 12, 4); b.str_s(2, 12, 8); b.b("sys_ret")

    # 6: ecs.set_vel(eid, vx, vy, vz)
    b.label("sys_6")
    load_valid_eid(0); add_comp_ptr(1, ECS_VEL, 0, sh=4)
    b.ldr_s(0, 12, 4); b.ldr_s(1, 12, 8); b.ldr_s(2, 12, 12)
    b.str_s(0, 1, 0); b.str_s(1, 1, 4); b.str_s(2, 1, 8)
    b.bl("ecs_wake_entity"); b.b("sys_ret")

    # 7: ecs.get_angvel(eid) -> wx, wy, wz
    b.label("sys_7")
    load_valid_eid(0); add_comp_ptr(1, ECS_ANGVEL, 0, sh=4)
    b.ldr_s(0, 1, 0); b.ldr_s(1, 1, 4); b.ldr_s(2, 1, 8)
    b.str_s(0, 12, 0); b.str_s(1, 12, 4); b.str_s(2, 12, 8); b.b("sys_ret")

    # 8: ecs.set_angvel(eid, wx, wy, wz)
    b.label("sys_8")
    load_valid_eid(0); add_comp_ptr(1, ECS_ANGVEL, 0, sh=4)
    b.ldr_s(0, 12, 4); b.ldr_s(1, 12, 8); b.ldr_s(2, 12, 12)
    b.str_s(0, 1, 0); b.str_s(1, 1, 4); b.str_s(2, 1, 8)
    b.bl("ecs_wake_entity"); b.b("sys_ret")

    # 9: ecs.set_rot_y(eid, yaw_rad)
    b.label("sys_9")
    load_valid_eid(2)
    b.ldr_s(0, 12, 4); b.load_f32(1, 0.5, tmp_w=0); b.fmul(0, 0, 1)
    b.stp_pre(2, 12, 31, -16); b.bl("fast_sincos"); b.ldp_post(2, 12, 31, 16)
    add_comp_ptr(3, ECS_ROT, 2, sh=4)
    b.str_u(31, 3, 0, w=True); b.str_s(0, 3, 4); b.str_u(31, 3, 8, w=True); b.str_s(1, 3, 12)
    b.mov(0, 2, w=True); b.bl("ecs_wake_entity")
    b.b("sys_ret")

    # 10: ecs.reset_entity(eid)
    b.label("sys_10")
    load_valid_eid(2)
    b.mov_imm64(3, OFF_ECS_RAW + 32); b.add_reg(3, 19, 3)
    b.movz(4, 112, w=True); b.mul(4, 2, 4); b.add_reg(3, 3, 4)
    b.ldr_u(5, 3, 0); add_comp_ptr(4, ECS_MASK, 2, sh=3);      b.str_u(5, 4, 0) # comp_mask + body_flags
    b.movz(5, 2, w=True); add_comp_ptr(4, ECS_MOVED, 2, sh=2); b.str_u(5, 4, 0, w=True)
    b.ldr_q(0, 3, 16); add_comp_ptr(4, ECS_POS, 2, sh=4);      b.str_q(0, 4, 0)
    add_comp_ptr(4, ECS_PREV_POS, 2, sh=4);                    b.str_q(0, 4, 0)
    b.ldr_q(0, 3, 32); add_comp_ptr(4, ECS_ROT, 2, sh=4);      b.str_q(0, 4, 0)
    add_comp_ptr(4, ECS_PREV_ROT, 2, sh=4);                    b.str_q(0, 4, 0)
    b.ldr_q(0, 3, 48); add_comp_ptr(4, ECS_VEL, 2, sh=4);      b.str_q(0, 4, 0)
    b.ldr_q(0, 3, 64); add_comp_ptr(4, ECS_ANGVEL, 2, sh=4);   b.str_q(0, 4, 0)
    b.mov(0, 2, w=True); b.bl("ecs_wake_entity")
    b.mov(13, 2); b.movz(10, 1, w=True); b.bl("ecs_rebuild_one")
    b.b("sys_ret")

    # 11: ecs.reset_all()
    b.label("sys_11")
    b.movz(0, 0, w=True); b.bl("ecs_load_from_raw"); b.bl("cloth_mend"); b.b("sys_ret")

    # 12: phys.apply_impulse(eid, jx, jy, jz, rx, ry, rz)
    b.label("sys_12")
    load_valid_eid(0)
    b.ldr_s(0, 12, 4);  b.ldr_s(1, 12, 8);  b.ldr_s(2, 12, 12)
    b.ldr_s(3, 12, 16); b.ldr_s(4, 12, 20); b.ldr_s(5, 12, 24)
    b.bl("ecs_apply_impulse_wake")
    b.b("sys_ret")

    # 13: phys.explode(cx, cy, cz, radius, strength): strength = blast impulse per area at the centre (Pa s); a body receives it on its mean
    #     projected area 2 (hx hy + hy hz + hx hz), so light, bulky things fly and dense ones shrug it off
    b.label("sys_13")
    b.ldr_s(16, 12, 0); b.ldr_s(17, 12, 4); b.ldr_s(18, 12, 8)
    b.ldr_s(19, 12, 12); b.ldr_s(20, 12, 16)
    b.fmul(21, 19, 19); b.load_f32(24, -1.0, tmp_w=0); b.b("s13_go")
    # 58: phys.shock(cx,cy,cz, reach, strength, r0, r1): the same blast, delivered only to bodies between r0 and r1 (one frame of an advancing front)
    b.label("sys_58")
    b.ldr_s(16, 12, 0); b.ldr_s(17, 12, 4); b.ldr_s(18, 12, 8)
    b.ldr_s(19, 12, 12); b.ldr_s(20, 12, 16)
    b.ldr_s(24, 12, 20); b.fmul(24, 24, 24); b.ldr_s(21, 12, 24); b.fmin(21, 21, 19); b.fmul(21, 21, 21)
    b.label("s13_go")
    b.mov_imm64(10, OFF_ECS_HDR); b.add_reg(10, 19, 10)
    b.ldr_u(11, 10, EH_N_ENT, w=True)
    b.movz(13, 0)
    b.label("s13_lp")
    b.cmp_reg(13, 11); b.bcc("hs", "sys_ret")
    add_comp_ptr(1, ECS_VEL, 13, sh=4); b.ldr_s(0, 1, 12); b.fcmp_zero(0); b.bcc("le", "s13_n")
    add_comp_ptr(1, ECS_POS, 13, sh=4)
    b.ldr_s(0, 1, 0); b.fsub(0, 0, 16)
    b.ldr_s(1, 1, 4); b.fsub(1, 1, 17)
    b.ldr_s(2, 1, 8); b.fsub(2, 2, 18)
    b.fmul(3, 0, 0); b.fmadd(3, 1, 1, 3); b.fmadd(3, 2, 2, 3)
    b.fcmp(3, 21); b.bcc("ge", "s13_n"); b.fcmp(3, 24); b.bcc("lt", "s13_n")
    b.load_f32(4, 0.04, tmp_w=1); b.fadd(3, 3, 4)
    b.fast_rsqrt(4, 3, 5)
    b.fmul(5, 3, 4)
    b.fdiv(5, 5, 19); b.load_f32(6, 1.0, tmp_w=1); b.fsub(5, 6, 5)
    b.fmul(5, 5, 20)
    add_comp_ptr(1, ECS_HALFEXT, 13, sh=4); b.ldr_s(6, 1, 0); b.ldr_s(7, 1, 4); b.ldr_s(22, 1, 8)
    b.fmul(23, 6, 7); b.fmadd(23, 7, 22, 23); b.fmadd(23, 6, 22, 23); b.fadd(23, 23, 23); b.fmul(5, 5, 23)
    b.fmul(4, 4, 5)
    b.fmul(0, 0, 4)
    b.load_f32(6, 0.40, tmp_w=1); b.fmul(6, 5, 6); b.fmul(1, 1, 4); b.fadd(1, 1, 6)      # the floor reflects part of the wave upwards
    b.fmul(2, 2, 4)
    add_comp_ptr(1, ECS_VEL, 13, sh=4); b.ldr_s(5, 1, 12); b.fmul(3, 0, 0); b.fmadd(3, 1, 1, 3); b.fmadd(3, 2, 2, 3); b.fsqrt(3, 3); b.fmul(3, 3, 5)
    b.load_f32(4, 13.0, tmp_w=1); b.fmax(3, 3, 4); b.fdiv(4, 4, 3); b.fmul(0, 0, 4); b.fmul(1, 1, 4); b.fmul(2, 2, 4)  # never faster than 13 m/s
    add_comp_ptr(1, ECS_HALFEXT, 13, sh=4); b.ldr_s(3, 1, 0); b.ldr_s(4, 1, 4); b.ldr_s(5, 1, 8)
    for q, k in ((3, 1.6), (4, -2.2), (5, 1.4)): b.fmul(q, q, q); b.load_f32(7, k, tmp_w=1); b.fmul(q, q, 7)   # arm ~ size^2 like the inertia: chips and crates pick up a similar spin
    b.mov(0, 13); b.bl("ecs_apply_impulse_wake")
    b.label("s13_n")
    b.add_imm(13, 13, 1); b.b("s13_lp")

    # 14: phys.set_gravity(gy)
    b.label("sys_14")
    b.ldr_s(0, 12, 0)
    b.mov_imm64(1, OFF_ECS_HDR); b.add_reg(1, 19, 1); b.str_s(0, 1, EH_GRAV_Y)
    b.bl("ecs_wake_all"); b.b("sys_ret")

    # 15: phys.raycast(impulse) -> eid, hx, hy, hz, is_target
    b.label("sys_15")
    b.ldr_s(0, 12, 0)
    b.stp_pre(12, 28, 31, -16); b.bl("ecs_fire_raycast"); b.ldp_post(12, 28, 31, 16)
    st_ldr(0, ST_LAST_HIT_ID, w=True)
    b.scvtf_s_w(0, 0); b.str_s(0, 12, 0)
    st_ldr_s(1, ST_HIT_X); b.str_s(1, 12, 4)
    st_ldr_s(1, ST_HIT_Y); b.str_s(1, 12, 8)
    st_ldr_s(1, ST_HIT_Z); b.str_s(1, 12, 12)
    b.load_f32(1, 0.0, tmp_w=1)
    b.movn(2, 0, w=True); b.cmp_reg(0, 2, w=True); b.bcc("eq", "s15_ret")
    add_comp_ptr(2, ECS_MASK, 0, sh=3); b.ldr_u(2, 2, 0, w=True)
    b.lsr_imm(2, 2, 4, w=True); b.movz(3, 1, w=True); b.and_reg(2, 2, 3, w=True)
    b.scvtf_s_w(1, 2)
    b.label("s15_ret")
    b.str_s(1, 12, 16); b.b("sys_ret")

    # 16..23: FPS Player & Camera APIs
    b.label("sys_16")
    st_ldr_s(0, ST_PLR_X); st_ldr_s(1, ST_PLR_Y); st_ldr_s(2, ST_PLR_Z)
    b.str_s(0, 12, 0); b.str_s(1, 12, 4); b.str_s(2, 12, 8); b.b("sys_ret")
    b.label("sys_17")
    b.ldr_s(0, 12, 0); b.ldr_s(1, 12, 4); b.ldr_s(2, 12, 8)
    st_str_s(0, ST_PLR_X); st_str_s(1, ST_PLR_Y); st_str_s(2, ST_PLR_Z); b.b("sys_ret")
    b.label("sys_18")
    st_ldr_s(0, ST_CAM_YAW); st_ldr_s(1, ST_CAM_PITCH)
    b.str_s(0, 12, 0); b.str_s(1, 12, 4); b.b("sys_ret")
    b.label("sys_19")
    b.ldr_s(0, 12, 0); b.ldr_s(1, 12, 4)
    st_str_s(0, ST_CAM_YAW); st_str_s(1, ST_CAM_PITCH); b.b("sys_ret")
    b.label("sys_20")
    b.ldr_s(1, 12, 0); st_ldr_s(0, ST_CAM_PITCH); b.fsub(0, 0, 1); st_str_s(0, ST_CAM_PITCH); b.b("sys_ret")
    b.label("sys_21")
    b.ldr_s(0, 12, 0); st_str_s(0, ST_MUZZLE_T); b.load_f32(1, 0.68, tmp_w=0); b.fmul(0, 0, 1); st_str_s(0, ST_MUZZLE_MAX)
    b.bl("bump_muzzle_seed")
    b.movz(0, 3, w=True); st_str(0, ST_ACTION_CLIP, w=True)
    b.load_f32(0, 0.0, tmp_w=0); st_str_s(0, ST_ACTION_T); b.b("sys_ret")
    b.label("sys_22")
    b.ldr_s(0, 12, 0); st_str_s(0, ST_PLR_VY); st_str(31, ST_PLR_GND, w=True); b.b("sys_ret")
    b.label("sys_23")
    b.ldr_s(0, 12, 0); b.fcvtzs_w_s(0, 0)
    b.movz(1, 1, w=True); b.lsl_reg(1, 1, 0, w=True)
    st_ldr(2, ST_KEY_MASK, w=True); b.and_reg(2, 2, 1, w=True)
    b.load_f32(0, 1.0, tmp_w=0); b.load_f32(1, 0.0, tmp_w=0)
    b.cmp_imm(2, 0, w=True); b.fcsel(0, 0, 1, 1); b.str_s(0, 12, 0); b.b("sys_ret")

    # 24..28: Lights & HUD APIs
    b.label("sys_24")
    b.ldr_s(0, 12, 0); b.fcvtzs_w_s(0, 0)
    b.cmp_imm(0, LUA_MAX_LIGHTS - 1, w=True); b.bcc("hi", "sys_ret")
    b.movz(1, 48, w=True); b.mul(0, 0, 1); b.movz(1, LUA_LIGHT_OV); b.add_reg(1, 24, 1); b.add_reg(1, 1, 0)
    b.movz(2, 1, w=True); b.str_u(2, 1, 0, w=True)
    b.ldr_s(0, 12, 4); b.str_s(0, 1, 4); b.ldr_s(0, 12, 8); b.str_s(0, 1, 8)
    b.ldr_s(0, 12, 12); b.str_s(0, 1, 12); b.ldr_s(0, 12, 16); b.str_s(0, 1, 16); b.b("sys_ret")
    b.label("sys_25")
    b.ldr_s(0, 12, 0); b.fcvtzs_w_s(0, 0)
    b.cmp_imm(0, LUA_MAX_LIGHTS - 1, w=True); b.bcc("hi", "sys_ret")
    b.movz(1, 48, w=True); b.mul(0, 0, 1); b.movz(1, LUA_LIGHT_OV); b.add_reg(1, 24, 1); b.add_reg(1, 1, 0)
    b.movz(2, 1, w=True); b.str_u(2, 1, 20, w=True)
    b.ldr_s(0, 12, 4); b.str_s(0, 1, 24); b.ldr_s(0, 12, 8); b.str_s(0, 1, 28); b.ldr_s(0, 12, 12); b.str_s(0, 1, 32); b.b("sys_ret")
    b.label("sys_26")
    b.ldr_s(0, 12, 0); st_str_s(0, ST_HIT_X); b.ldr_s(0, 12, 4); st_str_s(0, ST_HIT_Y)
    b.ldr_s(0, 12, 8); st_str_s(0, ST_HIT_Z); b.ldr_s(0, 12, 12); st_str_s(0, ST_HIT_SPARK_T); b.b("sys_ret")
    b.label("sys_27")
    b.ldr_s(0, 12, 0); b.fcvtzs_w_s(0, 0); st_str(0, ST_HUD_SCORE, w=True)
    b.ldr_s(0, 12, 4); b.fcvtzs_w_s(0, 0); st_str(0, ST_HUD_COMBO, w=True)
    st_ldr(0, ST_LAST_FPS); st_ldr(1, ST_LAST_MS)
    b.cbz(0, "sys_ret")
    b.bl("format_hud_str"); b.b("sys_ret")
    b.label("sys_28")
    b.ldr_s(0, 12, 0); b.fcvtzs_w_s(0, 0); st_str(0, ST_HUD_MODE, w=True); b.b("sys_ret")

    # 29..33: FPS Character & Locomotion APIs
    b.label("sys_29")
    b.ldr_s(0, 12, 0); b.fcvtzs_w_s(0, 0); st_str(0, ST_SKEL_CLIP, w=True); b.b("sys_ret")
    b.label("sys_30")
    b.ldr_s(0, 12, 0); b.fcvtzs_w_s(0, 0); st_str(0, ST_ACTION_CLIP, w=True)
    b.load_f32(0, 0.0, tmp_w=0); st_str_s(0, ST_ACTION_T); b.b("sys_ret")
    b.label("sys_31")
    st_ldr(0, ST_PLR_GND, w=True); b.scvtf_s_w(0, 0); b.str_s(0, 12, 0); b.b("sys_ret")
    b.label("sys_32")
    b.ldr_s(1, 12, 0); b.ldr_s(2, 12, 4)
    st_ldr_s(3, ST_PLR_X); b.fadd(3, 3, 1)
    b.load_f32(4, -13.5, tmp_w=0); b.fmax(3, 3, 4); b.load_f32(4, 13.5, tmp_w=0); b.fmin(3, 3, 4); st_str_s(3, ST_PLR_X)
    st_ldr_s(3, ST_PLR_Z); b.fadd(3, 3, 2)
    b.load_f32(4, -9.5, tmp_w=0); b.fmax(3, 3, 4); b.load_f32(4, 64.0, tmp_w=0); b.fmin(3, 3, 4); st_str_s(3, ST_PLR_Z)
    b.ldr_s(3, 12, 8); b.fcvtzs_w_s(0, 3)
    b.movz(5, 0, w=True); b.movz(1, 2048, w=True); b.cmp_imm(0, 0, w=True); b.csel(5, 1, 5, 1, w=True)
    b.ldr_s(0, 12, 12)
    b.stp_pre(12, 28, 31, -16); b.bl("ecs_player_collide"); b.ldp_post(12, 28, 31, 16); b.b("sys_ret")
    b.label("sys_33")
    st_ldr(0, ST_ACTION_CLIP, w=True); b.scvtf_s_w(0, 0); b.str_s(0, 12, 0); b.b("sys_ret")

    # =========================================================================
    # 34..54: Showcase range APIs - kinematic poses, impacts, exact rays, FX queue, HUD
    # =========================================================================
    # x2 = eid on entry. First pose of the frame copies CUR -> PREV (exact motion vectors), then MOVED = 2.
    # Clobbers x0, x1, x3, x4, x16, v0.
    b.label("s34_begin")
    add_comp_ptr(3, ECS_MOVED, 2, sh=2); b.ldr_u(4, 3, 0, w=True)
    b.cmp_imm(4, 2, w=True); b.bcc("eq", "s34_b_ret")
    b.movz(4, 2, w=True); b.str_u(4, 3, 0, w=True)
    add_comp_ptr(0, ECS_POS, 2, sh=4); add_comp_ptr(1, ECS_PREV_POS, 2, sh=4); b.ldr_q(0, 0, 0); b.str_q(0, 1, 0)
    add_comp_ptr(0, ECS_ROT_MAT, 2, sh=6); add_comp_ptr(1, ECS_PREV_MAT, 2, sh=6)
    for o in (0, 16, 32): b.ldr_q(0, 0, o); b.str_q(0, 1, o)
    b.label("s34_b_ret"); b.ret()

    # 34: ecs.set_pose(eid, x,y,z, qx,qy,qz,qw): velocity / spin are derived so contacts get carried along
    b.label("sys_34")
    load_valid_eid(2); b.bl("s34_begin")
    add_comp_ptr(1, ECS_MASK, 2, sh=3); b.ldr_u(5, 1, 4, w=True)
    add_comp_ptr(3, ECS_POS, 2, sh=4); add_comp_ptr(4, ECS_ROT, 2, sh=4)
    b.ldr_s(0, 3, 0); b.ldr_s(1, 3, 4); b.ldr_s(2, 3, 8)
    b.ldr_s(3, 12, 4); b.ldr_s(4, 12, 8); b.ldr_s(5, 12, 12)
    b.str_s(3, 3, 0); b.str_s(4, 3, 4); b.str_s(5, 3, 8)
    b.fsub(16, 3, 0); b.fsub(17, 4, 1); b.fsub(18, 5, 2)
    b.ldr_s(0, 4, 0); b.ldr_s(1, 4, 4); b.ldr_s(2, 4, 8); b.ldr_s(3, 4, 12)       # old quat
    b.ldr_s(4, 12, 16); b.ldr_s(5, 12, 20); b.ldr_s(6, 12, 24); b.ldr_s(7, 12, 28) # new quat
    b.str_s(4, 4, 0); b.str_s(5, 4, 4); b.str_s(6, 4, 8); b.str_s(7, 4, 12)
    b.cmp_imm(5, 3, w=True); b.bcc("ne", "s34_built")
    # dq = q_new * conj(q_old); w = 2 * dq.xyz * sign(dq.w) / dt
    b.fmul(19, 4, 3); b.fmsub(19, 7, 0, 19); b.fmsub(19, 5, 2, 19); b.fmadd(19, 6, 1, 19)
    b.fmul(20, 5, 3); b.fmsub(20, 7, 1, 20); b.fmsub(20, 6, 0, 20); b.fmadd(20, 4, 2, 20)
    b.fmul(21, 6, 3); b.fmsub(21, 7, 2, 21); b.fmsub(21, 4, 1, 21); b.fmadd(21, 5, 0, 21)
    b.fmul(22, 7, 3); b.fmadd(22, 4, 0, 22); b.fmadd(22, 5, 1, 22); b.fmadd(22, 6, 2, 22)
    st_ldr_s(23, ST_LUA_DT); b.load_f32(24, 0.0005, tmp_w=0); b.fmax(23, 23, 24)
    b.load_f32(24, 1.0, tmp_w=0); b.fdiv(23, 24, 23)
    b.fadd(24, 23, 23); b.fneg(25, 24); b.fcmp_zero(22); b.fcsel(24, 24, 25, 10)
    add_comp_ptr(1, ECS_VEL, 2, sh=4); add_comp_ptr(3, ECS_ANGVEL, 2, sh=4)
    for i in range(3):
        b.fmul(0, 16 + i, 23); b.str_s(0, 1, i * 4); b.fmul(0, 19 + i, 24); b.str_s(0, 3, i * 4)
    b.label("s34_built")
    b.mov(13, 2); b.movz(10, 0, w=True); b.bl("ecs_rebuild_one"); b.b("sys_ret")

    # 35: ecs.warp(eid, x,y,z): teleport, previous pose = new pose (no TAA / motion-blur streak)
    b.label("sys_35")
    load_valid_eid(2)
    b.ldr_s(0, 12, 4); b.ldr_s(1, 12, 8); b.ldr_s(2, 12, 12)
    for c in (ECS_POS, ECS_PREV_POS):
        add_comp_ptr(3, c, 2, sh=4); b.str_s(0, 3, 0); b.str_s(1, 3, 4); b.str_s(2, 3, 8)
    b.mov(0, 2); b.bl("ecs_wake_entity")
    add_comp_ptr(3, ECS_MOVED, 2, sh=2); b.movz(4, 2, w=True); b.str_u(4, 3, 0, w=True)
    b.mov(13, 2); b.movz(10, 1, w=True); b.bl("ecs_rebuild_one"); b.b("sys_ret")

    # 36: ecs.set_body(eid, flag, inv_mass): inv_mass <= 0 keeps the authored mass
    b.label("sys_36")
    load_valid_eid(2)
    b.ldr_s(0, 12, 4); b.fcvtzs_w_s(3, 0); add_comp_ptr(1, ECS_MASK, 2, sh=3); b.str_u(3, 1, 4, w=True)
    add_comp_ptr(1, ECS_SLEEP, 2, sh=2); b.str_u(31, 1, 0, w=True)
    add_comp_ptr(1, ECS_MOVED, 2, sh=2); b.movz(3, 2, w=True); b.str_u(3, 1, 0, w=True)
    b.ldr_s(0, 12, 8); b.fcmp_zero(0); b.bcc("le", "sys_ret")
    add_comp_ptr(1, ECS_VEL, 2, sh=4); b.ldr_s(1, 1, 12); b.str_s(0, 1, 12)
    b.fcmp_zero(1); b.bcc("le", "sys_ret")
    b.fdiv(1, 0, 1); add_comp_ptr(1, ECS_INERTIA, 2, sh=4)
    for o in (0, 4, 8): b.ldr_s(2, 1, o); b.fmul(2, 2, 1); b.str_s(2, 1, o)
    b.mov(13, 2); b.movz(10, 0, w=True); b.bl("ecs_rebuild_one"); b.b("sys_ret")

    # 37: ecs.get_quat(eid) -> qx,qy,qz,qw
    b.label("sys_37")
    load_valid_eid(2); add_comp_ptr(1, ECS_ROT, 2, sh=4)
    for o in range(0, 16, 4): b.ldr_s(0, 1, o); b.str_s(0, 12, o)
    b.b("sys_ret")

    # 38: ecs.set_mask(eid, mask)
    b.label("sys_38")
    load_valid_eid(2); b.ldr_s(0, 12, 4); b.fcvtzs_w_s(0, 0)
    add_comp_ptr(1, ECS_MASK, 2, sh=3); b.str_u(0, 1, 0, w=True); b.b("sys_ret")

    # 39: phys.impact(eid) -> closing speed (m/s, 0 = none), other eid (-1 = floor)
    b.label("sys_39")
    load_valid_eid(2); add_comp_ptr(1, ECS_IMPACT, 2, sh=3)
    b.ldr_s(0, 1, 0); b.ldr_u(0, 1, 4, w=True); b.scvtf_s_w(1, 0); b.str_s(0, 12, 0); b.str_s(1, 12, 4); b.b("sys_ret")

    # 40: phys.ray(ox,oy,oz, dx,dy,dz) -> eid, x,y,z, nx,ny,nz (no impulse; Lua decides what a hit means)
    b.label("sys_40")
    for i in range(6): b.ldr_s(16 + i, 12, i * 4)
    b.stp_pre(12, 28, 31, -16); b.stp_pre(20, 21, 31, -16)
    b.bl("ecs_ray_core"); b.scvtf_s_w(0, 21)
    b.ldp_post(20, 21, 31, 16); b.ldp_post(12, 28, 31, 16)
    b.str_s(0, 12, 0); b.str_s(26, 12, 4); b.str_s(27, 12, 8); b.str_s(28, 12, 12)
    b.str_s(12, 12, 16); b.str_s(13, 12, 20); b.str_s(14, 12, 24); b.b("sys_ret")

    # 41 / 42: FX queue (cleared before every on_update, drawn after shading): x1 = next 64B record
    def fx_slot():
        b.mov_imm64(2, OFF_FX); b.add_reg(2, 19, 2); b.ldr_u(3, 2, 0, w=True)
        b.cmp_imm(3, 1023, w=True); b.bcc("hs", "sys_ret")
        b.add_imm(4, 3, 1, w=True); b.str_u(4, 2, 0, w=True); b.add_reg(1, 2, 4, lsl=6)
    b.label("sys_41")
    fx_slot()
    b.ldr_s(0, 12, 0); b.fcvtzs_w_s(0, 0); b.str_u(0, 1, FX_KIND, w=True)
    for i in range(6): b.ldr_s(0, 12, 4 + i * 4); b.str_s(0, 1, FX_P0 + i * 4)
    b.ldr_s(0, 12, 28); b.str_s(0, 1, FX_RADIUS)
    for i in range(3): b.ldr_s(0, 12, 32 + i * 4); b.str_s(0, 1, FX_RGB + i * 4)
    b.ldr_s(0, 12, 44); b.str_s(0, 1, FX_ALPHA); b.b("sys_ret")
    b.label("sys_42")
    fx_slot()
    b.movz(0, FX_KIND_DECAL, w=True); b.str_u(0, 1, FX_KIND, w=True)
    for i in range(6): b.ldr_s(0, 12, i * 4); b.str_s(0, 1, FX_P0 + i * 4)
    b.ldr_s(0, 12, 24); b.str_s(0, 1, FX_RADIUS)
    for i in range(3): b.ldr_s(0, 12, 28 + i * 4); b.str_s(0, 1, FX_RGB + i * 4)
    b.ldr_s(0, 12, 40); b.str_s(0, 1, FX_ALPHA); b.b("sys_ret")

    # 66: fx.mark(x,y,z, nx,ny,nz, radius, tx,ty,tz, tile, opacity)
    b.label("sys_66")
    fx_slot()
    b.movz(0, FX_KIND_MARK, w=True); b.str_u(0, 1, FX_KIND, w=True)
    for i in range(6): b.ldr_s(0, 12, i * 4); b.str_s(0, 1, FX_P0 + i * 4)
    b.ldr_s(0, 12, 24); b.str_s(0, 1, FX_RADIUS)
    for i in range(3): b.ldr_s(0, 12, 28 + i * 4); b.str_s(0, 1, FX_RGB + i * 4)
    b.ldr_s(0, 12, 40); b.str_s(0, 1, FX_SOFT); b.ldr_s(0, 12, 44); b.str_s(0, 1, FX_ALPHA); b.b("sys_ret")

    # 43: hud.set_stats(seconds, magazine, reserve)
    b.label("sys_43")
    b.ldr_s(0, 12, 0); st_str_s(0, ST_HUD_TIME)
    b.ldr_s(0, 12, 4); b.fcvtzs_w_s(0, 0); st_str(0, ST_HUD_MAG, w=True)
    b.ldr_s(0, 12, 8); b.fcvtzs_w_s(0, 0); st_str(0, ST_HUD_RES, w=True)
    b.movz(0, 1, w=True); st_str(0, ST_HUD_STATS_ON, w=True); b.b("sys_ret")

    # 44: light.count(n)
    b.label("sys_44")
    b.ldr_s(0, 12, 0); b.fcvtzs_w_s(0, 0); b.cmp_imm(0, LUA_MAX_LIGHTS, w=True); b.bcc("hi", "sys_ret")
    st_str(0, ST_NUM_LIGHTS, w=True); b.b("sys_ret")

    # 55: light.beam(slot, x,y,z, reach, r,g,b, cone, half_length)
    b.label("sys_55")
    b.ldr_s(0, 12, 0); b.fcvtzs_w_s(0, 0); b.cmp_imm(0, LUA_MAX_BEAMS, w=True); b.bcc("hs", "sys_ret")
    b.movz(1, 48, w=True); b.mul(0, 0, 1); b.movz(1, LUA_BEAMS); b.add_reg(1, 24, 1); b.add_reg(1, 1, 0)
    for i in range(9): b.ldr_s(0, 12, 4 + i * 4); b.str_s(0, 1, i * 4)
    b.b("sys_ret")

    # 56: fps.set_dof(focus distance, amount 0..1)
    b.label("sys_56")
    b.ldr_s(0, 12, 0); b.ldr_s(1, 12, 4); b.load_f32(2, 0.02, tmp_w=0); b.fcmp(1, 2); b.bcc("le", "sys_56_off")
    st_str_s(0, ST_DOF_FOCUS); st_str_s(1, ST_DOF_LUA); b.movz(0, 1, w=True); st_str(0, ST_DOF_ON, w=True); b.b("sys_ret")
    b.label("sys_56_off")                                  # leaves a lens set by --dof or the DoF keys alone
    st_ldr(0, ST_DOF_LUA, w=True); b.cbz(0, "sys_ret"); st_str(31, ST_DOF_LUA, w=True); st_str(31, ST_DOF_ON, w=True); b.b("sys_ret")

    # 57: ecs.get_material(eid) -> mass kg, friction, bullet absorption, hardness
    b.label("sys_57")
    load_valid_eid(2); add_comp_ptr(1, ECS_MATERIAL, 2, sh=4)
    for o in range(0, 16, 4): b.ldr_s(0, 1, o); b.str_s(0, 12, o)
    b.b("sys_ret")

    # 45: ecs.get_half(eid) -> hx,hy,hz
    b.label("sys_45")
    load_valid_eid(2); add_comp_ptr(1, ECS_HALFEXT, 2, sh=4)
    for o in (0, 4, 8): b.ldr_s(0, 1, o); b.str_s(0, 12, o)
    b.b("sys_ret")

    # 46: hud.hit(alpha, kind)
    b.label("sys_46")
    b.ldr_s(0, 12, 0); st_str_s(0, ST_HUD_HIT_A)
    b.ldr_s(0, 12, 4); b.fcvtzs_w_s(0, 0); st_str(0, ST_HUD_HIT_K, w=True); b.b("sys_ret")

    # 47: ecs.set_quat(eid, qx,qy,qz,qw)
    b.label("sys_47")
    load_valid_eid(2); add_comp_ptr(1, ECS_ROT, 2, sh=4)
    for o in range(0, 16, 4): b.ldr_s(0, 12, 4 + o); b.str_s(0, 1, o)
    b.mov(0, 2); b.bl("ecs_wake_entity")
    b.mov(13, 2); b.movz(10, 1, w=True); b.bl("ecs_rebuild_one"); b.b("sys_ret")

    # 48: fps.get_forward() -> unit view direction
    b.label("sys_48")
    b.stp_pre(12, 28, 31, -16)
    st_ldr_s(0, ST_CAM_YAW); b.bl("fast_sincos"); b.fmov_s_s(14, 0); b.fmov_s_s(15, 1)
    st_ldr_s(0, ST_CAM_PITCH); b.bl("fast_sincos")
    b.ldp_post(12, 28, 31, 16)
    b.fmul(2, 14, 1); b.str_s(2, 12, 0); b.fneg(2, 0); b.str_s(2, 12, 4); b.fmul(2, 15, 1); b.str_s(2, 12, 8)
    b.b("sys_ret")

    # 49: phys.set_surface(eid, vx,vy,vz): conveyor-belt velocity of a static body
    b.label("sys_49")
    load_valid_eid(2); add_comp_ptr(1, ECS_VEL, 2, sh=4)
    for o in (0, 4, 8): b.ldr_s(0, 12, 4 + o); b.str_s(0, 1, o)
    b.b("sys_ret")

    # 50: hud.set_reload(progress)
    b.label("sys_50")
    b.ldr_s(0, 12, 0); st_str_s(0, ST_HUD_RELOAD); b.b("sys_ret")

    # 51: ecs.zero(eid): clear linear + angular velocity, keep inverse mass
    b.label("sys_51")
    load_valid_eid(2); add_comp_ptr(1, ECS_VEL, 2, sh=4); add_comp_ptr(3, ECS_ANGVEL, 2, sh=4)
    b.str_u(31, 1, 0); b.str_u(31, 1, 8, w=True); b.str_u(31, 3, 0); b.str_u(31, 3, 8, w=True)
    b.b("sys_ret")

    # 52: fps.set_viewmodel(x, y, z, pitch, yaw, roll): rigid overlay on every viewmodel bone, M = T * Ry * Rx * Rz
    b.label("sys_52")
    b.movz(0, 1, w=True); st_str(0, ST_VM_ON, w=True); st_str(0, ST_VM_DIRTY, w=True)
    for k, (sn, cs) in enumerate(((16, 17), (18, 19), (20, 21))): # (sx,cx) (sy,cy) (sz,cz)
        b.ldr_s(0, 12, 12 + k * 4); b.stp_pre(12, 28, 31, -16); b.bl("fast_sincos"); b.ldp_post(12, 28, 31, 16)
        b.fmov_s_s(sn, 0); b.fmov_s_s(cs, 1)
    b.add_imm(1, 27, ST_VM_M)
    b.fmul(22, 16, 20); b.fmul(23, 16, 21) # sx*sz, sx*cz
    b.fmul(0, 19, 21); b.fmadd(0, 18, 22, 0); b.str_s(0, 1, 0)                 # m00
    b.fmul(0, 17, 20); b.str_s(0, 1, 4)                                        # m10
    b.fmul(0, 18, 21); b.fnmsub(0, 19, 22, 0); b.str_s(0, 1, 8)                # m20
    b.fmul(0, 19, 20); b.fnmsub(0, 18, 23, 0); b.str_s(0, 1, 16)               # m01
    b.fmul(0, 17, 21); b.str_s(0, 1, 20)                                       # m11
    b.fmul(0, 18, 20); b.fmadd(0, 19, 23, 0); b.str_s(0, 1, 24)                # m21
    b.fmul(0, 18, 17); b.str_s(0, 1, 32); b.fneg(0, 16); b.str_s(0, 1, 36); b.fmul(0, 19, 17); b.str_s(0, 1, 40)
    for o in (0, 4, 8): b.ldr_s(0, 12, o); b.str_s(0, 1, 48 + o)
    for o in (12, 28, 44, 60): b.str_u(31, 1, o, w=True)
    b.b("sys_ret")

    # 53: fps.set_zoom(z): focal multiplier for world + viewmodel
    b.label("sys_53")
    b.ldr_s(0, 12, 0); b.load_f32(1, 0.5, tmp_w=0); b.fmax(0, 0, 1); b.load_f32(1, 4.0, tmp_w=0); b.fmin(0, 0, 1)
    st_str_s(0, ST_FPS_ZOOM); b.b("sys_ret")

    # 54: hud.crosshair(alpha, gap)
    b.label("sys_54")
    b.ldr_s(0, 12, 0); st_str_s(0, ST_XH_ALPHA); b.ldr_s(0, 12, 4); st_str_s(0, ST_XH_GAP); b.b("sys_ret")
    # 59: audio.play(clip_id, gain_l, gain_r, pitch) -> lock-free enqueue into OFF_AUDIO_STATE ring!
    b.label("sys_59")
    b.ldr_s(0, 12, 0); b.fcvtzs_w_s(0, 0)                  # w0 = clip_id
    b.ldr_s(0, 12, 4)                                      # s0 = gain_l
    b.ldr_s(1, 12, 8)                                      # s1 = gain_r
    b.ldr_s(2, 12, 12)                                     # s2 = pitch_mul
    b.movz(5, 0, w=True)
    b.b("sys_audio_enq")

    # 60: audio.play_3d(clip_id, wx, wy, wz, vol, pitch) -> 3D spatialized pan + distance attenuation -> enqueue!
    b.label("sys_60")
    b.stp_pre(12, 28, 31, -16)
    st_ldr_s(0, ST_CAM_YAW)
    b.bl("fast_sincos")                                    # s0 = sinY, s1 = cosY
    b.ldp_post(12, 28, 31, 16)
    b.ldr_s(2, 12, 4);  st_ldr_s(3, ST_PLR_X); b.fsub(2, 2, 3) # s2 = dx
    b.ldr_s(9, 12, 8);  st_ldr_s(3, ST_PLR_Y); b.fsub(9, 9, 3) # s9 = dy
    b.ldr_s(4, 12, 12); st_ldr_s(5, ST_PLR_Z); b.fsub(4, 4, 5) # s4 = dz
    # right_dot = dx * cosY - dz * sinY
    b.fmul(6, 2, 1); b.fmsub(6, 4, 0, 6)                   # s6 = right_dot
    # dist = sqrt(dx^2 + dy^2 + dz^2 + 0.64)
    b.fmul(7, 2, 2); b.fmadd(7, 9, 9, 7); b.fmadd(7, 4, 4, 7)
    b.load_f32(8, 0.64, tmp_w=1); b.fadd(7, 7, 8); b.fsqrt(7, 7)
    b.fdiv(6, 6, 7)                                        # s6 = pan in [-1..+1]
    b.load_f32(8, 48000 / 343, tmp_w=1); b.fmul(8, 8, 7); b.fcvtzs_w_s(5, 8)   # w5 = samples the sound takes to get here at 343 m/s
    b.load_f32(8, -1.0, tmp_w=1); b.fmax(6, 6, 8)
    b.load_f32(8,  1.0, tmp_w=1); b.fmin(6, 6, 8)
    # Distance attenuation: att = clamp(2.8 / (dist + 1.8), 0.12, 1.0)
    b.load_f32(8, 1.8, tmp_w=1); b.fadd(7, 7, 8)
    b.load_f32(8, 2.8, tmp_w=1); b.fdiv(7, 8, 7)
    b.load_f32(8, 0.12, tmp_w=1); b.fmax(7, 7, 8)
    b.load_f32(8, 1.00, tmp_w=1); b.fmin(7, 7, 8)
    b.ldr_s(8, 12, 16); b.fmul(7, 7, 8)                    # s7 = vol * att
    b.load_f32(8, 0.42, tmp_w=1); b.fmul(6, 6, 8)          # s6 = 0.42 * pan
    b.load_f32(8, 0.65, tmp_w=1)
    b.fsub(0, 8, 6); b.fmul(0, 0, 7)                       # s0 = gain_l
    b.fadd(1, 8, 6); b.fmul(1, 1, 7)                       # s1 = gain_r
    b.ldr_s(2, 12, 20)                                     # s2 = pitch_mul
    b.ldr_s(3, 12, 0); b.fcvtzs_w_s(0, 3)                  # w0 = clip_id

    b.b("sys_audio_enq")

    # 62..65: cloth.shoot(x,y,z, dx,dy,dz, dv) -> banner or -1, share of the way | cloth.push(x,y,z, radius, vx,vy,vz, radial v) | cloth.wind(x, z) | cloth.mend()
    b.label("sys_62")
    for i in range(7): b.ldr_s(i, 12, 4 * i)
    b.bl("cloth_shoot"); b.scvtf_s_w(1, 0); b.str_s(1, 12, 0); b.str_s(0, 12, 4); b.b("sys_ret")
    b.label("sys_63")
    for i in range(8): b.ldr_s(i, 12, 4 * i)
    b.bl("cloth_kick"); b.b("sys_ret")
    b.label("sys_64")
    b.ldr_s(0, 12, 0); b.ldr_s(1, 12, 4); b.mov_imm64(0, OFF_CLOTH_CTL); b.add_reg(0, 19, 0); b.str_s(0, 0, CC_WX); b.str_s(1, 0, CC_WZ); b.b("sys_ret")
    b.label("sys_65"); b.bl("cloth_mend"); b.b("sys_ret")

    # Shared lock-free SPSC audio queue push: w0=clip_id, w5=delay in samples, s0=gain_l, s1=gain_r, s2=pitch_mul
    b.label("sys_audio_enq")
    b.mov_imm64(1, OFF_AUDIO_STATE); b.add_reg(1, 19, 1)   # x1 = audio_state
    b.ldr_u(2, 1, AS_CMD_HEAD, w=True)                     # w2 = head
    b.ldr_u(3, 1, AS_CMD_TAIL, w=True); b.sub_reg(3, 2, 3, w=True); b.cmp_imm(3, 32, w=True); b.bcc("hs", "sys_ret") # full (or nobody listening): drop the cue
    b.movz(3, 31, w=True); b.and_reg(3, 2, 3, w=True)
    b.lsl_imm(3, 3, 5)                                     # slot_off = (head & 31) * 32
    b.add_imm(4, 1, AS_CMD_RING); b.add_reg(4, 4, 3)       # x4 = &ring[slot]
    b.str_u(0, 4, 0, w=True)                               # clip_id
    b.str_u(5, 4, 4, w=True)                               # delay_samples
    b.str_s(0, 4, 8)                                       # gain_l
    b.str_s(1, 4, 12)                                      # gain_r
    b.str_s(2, 4, 16)                                      # pitch_mul
    b.dmb_ish()
    b.add_imm(2, 2, 1, w=True); b.str_u(2, 1, AS_CMD_HEAD, w=True)
    b.b("sys_ret")

    # 61: audio.mode(script owns the cues, master volume, music volume)
    b.label("sys_61")
    b.mov_imm64(1, OFF_AUDIO_STATE); b.add_reg(1, 19, 1)
    b.ldr_s(0, 12, 0); b.fcvtzs_w_s(0, 0); b.str_u(0, 1, AS_MANUAL, w=True)
    b.load_f32(3, 1.0, tmp_w=0); b.load_f32(4, 0.0, tmp_w=0)
    for o, f in ((4, AS_DUCK_MASTER), (8, AS_DUCK_MUSIC)): b.ldr_s(0, 12, o); b.fmax(0, 0, 4); b.fmin(0, 0, 3); b.fsub(0, 3, 0); b.str_s(0, 1, f)
    b.b("sys_ret")
