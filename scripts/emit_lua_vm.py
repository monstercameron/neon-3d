#!/usr/bin/env python3
"""
Pure-zerolang AArch64 Register-Based Lua Bytecode VM ("NLUA") for neon-3d.
Emitted directly into src/aarch64/neon3d_m1_obj.hex via A64HexBuilder (zero C/asm/libc/GC).

Arena Layout (inside 1424 MiB virtual arena, 0x55380000..0x553D0000):
  OFF_LUA_RAW    = 0x55380000  (256 KiB) Loaded .nlua binary ("NLUA" header + u32 code[] + f32 consts[])
  OFF_LUA_VM     = 0x553C0000  ( 64 KiB) L1d-hot VM state:
    +0x0000: LUA_GLOBALS   (256 x f32 = 1 KiB)
    +0x0400: LUA_ARRAYS    (16 x 64 x f32 = 4 KiB) zero-GC flat Lua arrays!
    +0x1400: LUA_REGS      (1024 x f32 = 4 KiB) sliding call-frame register window
    +0x2400: LUA_CALLSTK   (64 x 16B = 1 KiB) call stack (ret_pc, saved_rbase)
    +0x2800: LUA_LIGHT_OV  (6 x 32B = 192 B) Lua dynamic light overrides:
               [0]=pos_ov_flag, [4]=px, [8]=py, [12]=pz, [16]=radius,
               [20]=col_ov_flag (u32), [24]=cr, [28]=cg  -- wait, make 48B/light for full 16B align:
               (6 x 48B = 288 B): [0]=pos_flag, [4]=px, [8]=py, [12]=pz, [16]=rad, [20]=col_flag, [24]=cr, [28]=cg, [32]=cb
    +0x2A00: LUA_META      (64 B): [0]=code_ptr(u64), [8]=const_ptr(u64), [16]=n_code, [20]=pc_init,
                                   [24]=pc_update, [28]=pc_hit, [32]=pc_key, [36]=prng_state
"""

from emit_ecs_jolt import (
    OFF_ECS_HDR, OFF_ECS_COMP, OFF_ECS_RAW, EH_N_ENT, EH_GRAV_Y,
    ECS_MASK, ECS_POS, ECS_ROT, ECS_PREV_POS, ECS_PREV_ROT, ECS_VEL, ECS_ANGVEL,
    ECS_HALFEXT, ECS_AABB_MIN, ECS_AABB_MAX, ECS_ROT_MAT, ECS_PREV_MAT
)

OFF_LUA_RAW   = 0x55380000
OFF_LUA_VM    = 0x553C0000

LUA_GLOBALS   = 0x0000
LUA_ARRAYS    = 0x0400
LUA_REGS      = 0x1400
LUA_CALLSTK   = 0x2400
LUA_LIGHT_OV  = 0x2800  # 6 x 48B = 288 B (stride 48)
LUA_META      = 0x2A00

LM_CODE_PTR   = LUA_META + 0x00  # u64
LM_CONST_PTR  = LUA_META + 0x08  # u64
LM_N_CODE     = LUA_META + 0x10  # u32
LM_PC_INIT    = LUA_META + 0x14  # u32
LM_PC_UPDATE  = LUA_META + 0x18  # u32
LM_PC_HIT     = LUA_META + 0x1C  # u32
LM_PC_KEY     = LUA_META + 0x20  # u32
LM_PRNG       = LUA_META + 0x24  # u32
LM_PC_MBTN    = LUA_META + 0x28  # u32 (on_mouse_btn callback!)

def emit_lua_vm_subsystem(b, st_ldr, st_str, st_ldr_s, st_str_s, ST):
    """Emit pure AArch64 Lua register bytecode VM + 29 native ECS/Physics/FPS/Light/HUD APIs."""
    ST_LUA_PTR     = ST["ST_LUA_PTR"]
    ST_LUA_ON      = ST["ST_LUA_ON"]
    ST_HUD_SCORE   = ST["ST_HUD_SCORE"]
    ST_HUD_COMBO   = ST["ST_HUD_COMBO"]
    ST_HUD_MODE    = ST["ST_HUD_MODE"]
    ST_LAST_FPS    = ST["ST_LAST_FPS"]
    ST_LAST_MS     = ST["ST_LAST_MS"]
    ST_LAST_HIT_ID = ST["ST_LAST_HIT_ID"]
    ST_ECS_ON      = ST["ST_ECS_ON"]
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

    def add_comp_ptr(xd, comp_off, x_eid, sh=4):
        b.mov_imm64(16, OFF_ECS_COMP + comp_off)
        b.add_reg(xd, 19, 16)
        if sh: b.add_reg(xd, xd, x_eid, lsl=sh)
        else:  b.add_reg(xd, xd, x_eid)

    # Helper to load/store VM float register at x23 + (idx_reg << 2)
    def ldr_vreg(sd, r_idx):
        b.add_reg(16, 23, r_idx, lsl=2); b.ldr_s(sd, 16, 0)
    def str_vreg(sd, r_idx):
        b.add_reg(16, 23, r_idx, lsl=2); b.str_s(sd, 16, 0)

    # =========================================================================
    # 1) load_lua: Load (or live F5 hot-reload!) --lua <path.nlua> and run on_init()
    # =========================================================================
    b.label("load_lua")
    b.stp_pre(29, 30, 31, -16)
    b.stp_pre(20, 21, 31, -16)

    st_ldr(1, ST_LUA_PTR)
    b.cbz(1, "llua_ret")

    # openat(AT_FDCWD=-100, path, O_RDONLY=0, 0)
    b.movn(0, 99); b.movz(2, 0); b.movz(3, 0); b.movz(8, 56); b.svc(0)
    b.cmp_imm(0, 0); b.bcc("lt", "llua_ret")
    b.mov(10, 0)
    b.mov_imm64(11, OFF_LUA_RAW); b.add_reg(11, 19, 11)
    b.mov(0, 10); b.mov(1, 11); b.mov_imm64(2, 256*1024); b.movz(8, 63); b.svc(0)
    b.mov(12, 0)
    b.mov(0, 10); b.movz(8, 57); b.svc(0) # close
    b.cmp_imm(12, 64); b.bcc("lt", "llua_ret")

    # Verify magic == "NLUA" (0x41554C4E)
    b.ldr_u(0, 11, 0, w=True)
    b.mov_imm32(1, 0x41554C4E)
    b.cmp_reg(0, 1, w=True); b.bcc("ne", "llua_ret")

    # Zero OFF_LUA_VM (12 KiB = 384 x 32B NEON stores)
    b.mov_imm64(20, OFF_LUA_VM); b.add_reg(20, 19, 20)
    b.movz(0, 0, w=True); b.dup_4s(0, 0); b.dup_4s(1, 0)
    b.mov(2, 20); b.movz(3, 384, w=True)
    b.label("llua_clr")
    b.stp_q_post(0, 1, 2, 32); b.sub_imm(3, 3, 1, w=True); b.cbnz(3, "llua_clr")

    # Populate LUA_META from 64B header at x11
    b.add_imm(0, 11, 64) # code_ptr
    b.str_u(0, 20, LM_CODE_PTR)
    b.ldr_u(1, 11, 8, w=True)  # n_code
    b.str_u(1, 20, LM_N_CODE, w=True)
    b.add_reg(2, 0, 1, lsl=2)  # const_ptr = code_ptr + n_code*4
    b.str_u(2, 20, LM_CONST_PTR)
    b.ldr_u(0, 11, 20, w=True); b.str_u(0, 20, LM_PC_INIT, w=True)
    b.ldr_u(0, 11, 24, w=True); b.str_u(0, 20, LM_PC_UPDATE, w=True)
    b.ldr_u(0, 11, 28, w=True); b.str_u(0, 20, LM_PC_HIT, w=True)
    b.ldr_u(0, 11, 32, w=True); b.str_u(0, 20, LM_PC_KEY, w=True)
    b.ldr_u(0, 11, 36, w=True); b.str_u(0, 20, LM_PC_MBTN, w=True)
    b.mov_imm32(0, 0x1337BEEF); b.str_u(0, 20, LM_PRNG, w=True)

    b.movz(0, 1, w=True); st_str(0, ST_LUA_ON, w=True)

    # Execute top-level script body (pc = 0) to initialize module-level globals, then call on_init()!
    b.movz(0, 0, w=True); b.bl("lua_vm_exec")
    b.ldr_u(0, 20, LM_PC_INIT, w=True)
    b.movn(1, 0, w=True); b.cmp_reg(0, 1, w=True); b.bcc("eq", "llua_ret")
    b.bl("lua_vm_exec")

    b.label("llua_ret")
    b.ldp_post(20, 21, 31, 16)
    b.ldp_post(29, 30, 31, 16); b.ret()

    # =========================================================================
    # 2) Callback Entrypoints: lua_call_update(s0=dt, s1=elapsed),
    #    lua_call_hit(w0=eid, s0=hx, s1=hy, s2=hz), lua_call_key(w0=keycode)
    # =========================================================================
    b.label("lua_call_update")
    b.stp_pre(29, 30, 31, -16)
    st_ldr(2, ST_LUA_ON, w=True); b.cbz(2, "lcu_ret")
    b.mov_imm64(10, OFF_LUA_VM); b.add_reg(10, 19, 10)
    b.ldr_u(0, 10, LM_PC_UPDATE, w=True)
    b.movn(1, 0, w=True); b.cmp_reg(0, 1, w=True); b.bcc("eq", "lcu_ret")
    b.movz(11, LUA_REGS); b.add_reg(11, 10, 11)
    b.str_s(0, 11, 0); b.str_s(1, 11, 4) # r0 = dt, r1 = elapsed
    b.bl("lua_vm_exec")
    b.label("lcu_ret")
    b.ldp_post(29, 30, 31, 16); b.ret()

    b.label("lua_call_hit")
    b.stp_pre(29, 30, 31, -16)
    st_ldr(2, ST_LUA_ON, w=True); b.cbz(2, "lch_ret")
    b.mov_imm64(10, OFF_LUA_VM); b.add_reg(10, 19, 10)
    b.ldr_u(3, 10, LM_PC_HIT, w=True)
    b.movn(1, 0, w=True); b.cmp_reg(3, 1, w=True); b.bcc("eq", "lch_ret")
    # Check is_target = (ECS_MASK[eid] >> 4) & 1
    add_comp_ptr(4, ECS_MASK, 0, sh=3)
    b.ldr_u(4, 4, 0, w=True); b.lsr_imm(4, 4, 4, w=True); b.movz(5, 1, w=True); b.and_reg(4, 4, 5, w=True)
    b.movz(11, LUA_REGS); b.add_reg(11, 10, 11)
    b.scvtf_s_w(5, 0); b.str_s(5, 11, 0)  # r0 = float(eid)
    b.str_s(0, 11, 4); b.str_s(1, 11, 8); b.str_s(2, 11, 12) # r1..r3 = hx, hy, hz
    b.scvtf_s_w(5, 4); b.str_s(5, 11, 16) # r4 = is_target (0 or 1)
    b.mov(0, 3); b.bl("lua_vm_exec")
    b.label("lch_ret")
    b.ldp_post(29, 30, 31, 16); b.ret()

    b.label("lua_call_key")
    b.stp_pre(29, 30, 31, -16)
    st_ldr(2, ST_LUA_ON, w=True); b.cbz(2, "lck_ret")
    b.mov_imm64(10, OFF_LUA_VM); b.add_reg(10, 19, 10)
    b.ldr_u(3, 10, LM_PC_KEY, w=True)
    b.movn(1, 0, w=True); b.cmp_reg(3, 1, w=True); b.bcc("eq", "lck_ret")
    b.movz(11, LUA_REGS); b.add_reg(11, 10, 11)
    b.scvtf_s_w(0, 0); b.str_s(0, 11, 0)  # r0 = float(evdev_keycode)
    b.mov(0, 3); b.bl("lua_vm_exec")
    b.label("lck_ret")
    b.ldp_post(29, 30, 31, 16); b.ret()

    b.label("lua_call_mouse_btn")
    b.stp_pre(29, 30, 31, -16)
    st_ldr(2, ST_LUA_ON, w=True); b.cbz(2, "lcmb_ret")
    b.mov_imm64(10, OFF_LUA_VM); b.add_reg(10, 19, 10)
    b.ldr_u(3, 10, LM_PC_MBTN, w=True)
    b.movn(4, 0, w=True); b.cmp_reg(3, 4, w=True); b.bcc("eq", "lcmb_ret")
    b.movz(11, LUA_REGS); b.add_reg(11, 10, 11)
    b.scvtf_s_w(0, 0); b.str_s(0, 11, 0)  # r0 = float(button, e.g. 272 = BTN_LEFT)
    b.scvtf_s_w(1, 1); b.str_s(1, 11, 4)  # r1 = float(state: 0=up, 1=down)
    b.mov(0, 3); b.bl("lua_vm_exec")
    b.label("lcmb_ret")
    b.ldp_post(29, 30, 31, 16); b.ret()

    # =========================================================================
    # 3) lua_vm_exec(w0 = start_pc): Core AArch64 Register Bytecode Interpreter!
    #    Preserves all engine callee-saved registers (x20..x28)!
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
    b.mov(22, 0)                                 # x22 = pc
    b.movz(23, LUA_REGS); b.add_reg(23, 24, 23)  # x23 = frame register base
    b.movz(25, 0)                     # x25 = call depth
    b.mov_imm32(26, 65536)            # x26 = gas budget (never hangs!)
    b.ldr_u(28, 24, LM_N_CODE, w=True)# x28 = n_code

    b.label("lvm_loop")
    b.cbz(26, "lvm_exit")
    b.sub_imm(26, 26, 1)
    b.cmp_reg(22, 28); b.bcc("hs", "lvm_exit")
    b.add_reg(0, 20, 22, lsl=2)
    b.ldr_u(10, 0, 0, w=True)         # w10 = instruction word
    b.add_imm(22, 22, 1)              # pc++

    # Decode fields: w11=op, w12=A, w13=B, w14=C, w15=Bx (u16)
    b.movz(0, 255, w=True)
    b.and_reg(11, 10, 0, w=True)
    b.lsr_imm(12, 10, 8, w=True);  b.and_reg(12, 12, 0, w=True)
    b.lsr_imm(15, 10, 16, w=True)  # w15 = u16 Bx
    b.and_reg(13, 15, 0, w=True)   # w13 = B
    b.lsr_imm(14, 10, 24, w=True)  # w14 = C

    # Fast 4-level binary dispatch across opcodes 0x00..0x18!
    b.cmp_imm(11, 0x0C, w=True); b.bcc("hs", "lvm_hi")
    # 0x00..0x0B
    b.cmp_imm(11, 0x06, w=True); b.bcc("hs", "lvm_06_0b")
    b.cbz(11, "lvm_loop") # 0x00 NOP
    b.cmp_imm(11, 0x01, w=True); b.bcc("eq", "op_loadk")
    b.cmp_imm(11, 0x02, w=True); b.bcc("eq", "op_mov")
    b.cmp_imm(11, 0x03, w=True); b.bcc("eq", "op_getg")
    b.cmp_imm(11, 0x04, w=True); b.bcc("eq", "op_setg")
    b.b("op_getarr") # 0x05

    b.label("lvm_06_0b")
    b.cmp_imm(11, 0x06, w=True); b.bcc("eq", "op_setarr")
    b.cmp_imm(11, 0x07, w=True); b.bcc("eq", "op_add")
    b.cmp_imm(11, 0x08, w=True); b.bcc("eq", "op_sub")
    b.cmp_imm(11, 0x09, w=True); b.bcc("eq", "op_mul")
    b.cmp_imm(11, 0x0A, w=True); b.bcc("eq", "op_div")
    b.b("op_mod") # 0x0B

    b.label("lvm_hi")
    b.cmp_imm(11, 0x12, w=True); b.bcc("hs", "lvm_12_18")
    b.cmp_imm(11, 0x0C, w=True); b.bcc("eq", "op_neg")
    b.cmp_imm(11, 0x0D, w=True); b.bcc("eq", "op_not")
    b.cmp_imm(11, 0x0E, w=True); b.bcc("eq", "op_eq")
    b.cmp_imm(11, 0x0F, w=True); b.bcc("eq", "op_ne")
    b.cmp_imm(11, 0x10, w=True); b.bcc("eq", "op_lt")
    b.b("op_le") # 0x11

    b.label("lvm_12_18")
    b.cmp_imm(11, 0x12, w=True); b.bcc("eq", "op_jmp")
    b.cmp_imm(11, 0x13, w=True); b.bcc("eq", "op_jz")
    b.cmp_imm(11, 0x14, w=True); b.bcc("eq", "op_jnz")
    b.cmp_imm(11, 0x15, w=True); b.bcc("eq", "op_call")
    b.cmp_imm(11, 0x16, w=True); b.bcc("eq", "op_ret")
    b.cmp_imm(11, 0x17, w=True); b.bcc("eq", "op_math")
    b.cmp_imm(11, 0x18, w=True); b.bcc("eq", "op_sys")
    b.b("lvm_loop")

    # --- Opcode Handlers ---
    b.label("op_loadk") # R[A] = K[Bx]
    b.add_reg(0, 21, 15, lsl=2); b.ldr_s(0, 0, 0); str_vreg(0, 12); b.b("lvm_loop")

    b.label("op_mov") # R[A] = R[B]
    ldr_vreg(0, 13); str_vreg(0, 12); b.b("lvm_loop")

    b.label("op_getg") # R[A] = G[Bx & 255]
    b.movz(0, 255, w=True); b.and_reg(15, 15, 0, w=True)
    b.add_reg(0, 24, 15, lsl=2); b.ldr_s(0, 0, 0); str_vreg(0, 12); b.b("lvm_loop")

    b.label("op_setg") # G[Bx & 255] = R[A]
    b.movz(0, 255, w=True); b.and_reg(15, 15, 0, w=True)
    ldr_vreg(0, 12); b.add_reg(1, 24, 15, lsl=2); b.str_s(0, 1, 0); b.b("lvm_loop")

    b.label("op_getarr") # R[A] = ARR[C*64 + (int(R[B]) & 63)]
    ldr_vreg(0, 13); b.fcvtzs_w_s(0, 0)
    b.movz(1, 63, w=True); b.and_reg(0, 0, 1, w=True)
    b.lsl_imm(1, 14, 6, w=True); b.add_reg(0, 0, 1, w=True)
    b.add_imm(1, 24, LUA_ARRAYS); b.add_reg(1, 1, 0, lsl=2)
    b.ldr_s(0, 1, 0); str_vreg(0, 12); b.b("lvm_loop")

    b.label("op_setarr") # ARR[C*64 + (int(R[A]) & 63)] = R[B]
    ldr_vreg(0, 12); b.fcvtzs_w_s(0, 0)
    b.movz(1, 63, w=True); b.and_reg(0, 0, 1, w=True)
    b.lsl_imm(1, 14, 6, w=True); b.add_reg(0, 0, 1, w=True)
    ldr_vreg(0, 13)
    b.add_imm(1, 24, LUA_ARRAYS); b.add_reg(1, 1, 0, lsl=2)
    b.str_s(0, 1, 0); b.b("lvm_loop")

    b.label("op_add")
    ldr_vreg(0, 13); ldr_vreg(1, 14); b.fadd(0, 0, 1); str_vreg(0, 12); b.b("lvm_loop")
    b.label("op_sub")
    ldr_vreg(0, 13); ldr_vreg(1, 14); b.fsub(0, 0, 1); str_vreg(0, 12); b.b("lvm_loop")
    b.label("op_mul")
    ldr_vreg(0, 13); ldr_vreg(1, 14); b.fmul(0, 0, 1); str_vreg(0, 12); b.b("lvm_loop")
    b.label("op_div")
    ldr_vreg(0, 13); ldr_vreg(1, 14); b.fdiv(0, 0, 1); str_vreg(0, 12); b.b("lvm_loop")
    b.label("op_mod") # a - floor(a/b)*b
    ldr_vreg(0, 13); ldr_vreg(1, 14)
    b.fdiv(2, 0, 1); b.fcvtms_w_s(0, 2); b.scvtf_s_w(2, 0); b.fmsub(0, 2, 1, 0)
    str_vreg(0, 12); b.b("lvm_loop")

    b.label("op_neg")
    ldr_vreg(0, 13); b.fneg(0, 0); str_vreg(0, 12); b.b("lvm_loop")

    b.label("op_not")
    ldr_vreg(0, 13); b.load_f32(1, 1.0, tmp_w=0); b.load_f32(2, 0.0, tmp_w=0)
    b.fcmp_zero(0); b.fcsel(0, 1, 2, 0); str_vreg(0, 12); b.b("lvm_loop")

    for lbl, cc in (("op_eq", 0), ("op_ne", 1), ("op_lt", 11), ("op_le", 13)):
        b.label(lbl)
        ldr_vreg(0, 13); ldr_vreg(1, 14)
        b.load_f32(2, 1.0, tmp_w=0); b.load_f32(3, 0.0, tmp_w=0)
        b.fcmp(0, 1); b.fcsel(0, 2, 3, cc); str_vreg(0, 12); b.b("lvm_loop")

    b.label("op_jmp")
    b.sxth(15, 15) # signed 16-bit offset in w15 -> sign extend to x15!
    b.sxtw_add(22, 22, 15) if False else None
    # Clean sign-extend w15 -> x15 via lsl #48 / asr #48? Even simpler: check bit 15!
    b.movz(0, 0x8000, w=True); b.and_reg(0, 15, 0, w=True); b.cbz(0, "ojmp_pos")
    b.mov_imm32(0, 0xFFFF); b.and_reg(15, 15, 0, w=True)
    b.mov_imm32(0, 65536); b.sub_reg(15, 0, 15, w=True) # abs(-sBx)
    b.sub_reg(22, 22, 15); b.b("lvm_loop")
    b.label("ojmp_pos")
    b.add_reg(22, 22, 15); b.b("lvm_loop")

    b.label("op_jz")
    ldr_vreg(0, 12); b.fcmp_zero(0); b.bcc("eq", "op_jmp"); b.b("lvm_loop")
    b.label("op_jnz")
    ldr_vreg(0, 12); b.fcmp_zero(0); b.bcc("ne", "op_jmp"); b.b("lvm_loop")

    b.label("op_call") # push (ret_pc=x22, saved_rbase=x23) onto LUA_CALLSTK[x25++]; x23 += A*4; x22 = Bx
    b.cmp_imm(25, 62); b.bcc("hs", "lvm_loop")
    b.movz(0, LUA_CALLSTK); b.add_reg(0, 24, 0); b.add_reg(0, 0, 25, lsl=4)
    b.str_u(22, 0, 0); b.str_u(23, 0, 8)
    b.add_imm(25, 25, 1)
    b.add_reg(23, 23, 12, lsl=2)
    b.mov(22, 15)
    b.b("lvm_loop")

    b.label("op_ret") # val = R[A]; if depth==0 exit; else store val at R[0] of callee (= caller's R[call_A]!), pop!
    ldr_vreg(0, 12)
    b.cbz(25, "lvm_exit")
    b.str_s(0, 23, 0) # callee's r0 IS caller's r[call_A]!
    b.sub_imm(25, 25, 1)
    b.movz(0, LUA_CALLSTK); b.add_reg(0, 24, 0); b.add_reg(0, 0, 25, lsl=4)
    b.ldr_u(22, 0, 0); b.ldr_u(23, 0, 8)
    b.b("lvm_loop")

    # --- MATH Builtins (0=sin, 1=cos, 2=sqrt, 3=abs, 4=floor, 5=min, 6=max, 7=random) ---
    b.label("op_math")
    b.cmp_imm(14, 0, w=True); b.bcc("ne", "om_1")
    ldr_vreg(0, 13); b.bl("fast_sincos"); str_vreg(0, 12); b.b("lvm_loop")
    b.label("om_1")
    b.cmp_imm(14, 1, w=True); b.bcc("ne", "om_2")
    ldr_vreg(0, 13); b.bl("fast_sincos"); str_vreg(1, 12); b.b("lvm_loop")
    b.label("om_2")
    b.cmp_imm(14, 2, w=True); b.bcc("ne", "om_3")
    ldr_vreg(0, 13); b.load_f32(1, 0.0, tmp_w=0); b.fmax(0, 0, 1); b.fsqrt(0, 0); str_vreg(0, 12); b.b("lvm_loop")
    b.label("om_3")
    b.cmp_imm(14, 3, w=True); b.bcc("ne", "om_4")
    ldr_vreg(0, 13); b.fabs(0, 0); str_vreg(0, 12); b.b("lvm_loop")
    b.label("om_4")
    b.cmp_imm(14, 4, w=True); b.bcc("ne", "om_5")
    ldr_vreg(0, 13); b.fcvtms_w_s(0, 0); b.scvtf_s_w(0, 0); str_vreg(0, 12); b.b("lvm_loop")
    b.label("om_5")
    b.cmp_imm(14, 5, w=True); b.bcc("ne", "om_6")
    b.add_reg(0, 23, 13, lsl=2); b.ldr_s(0, 0, 0); b.ldr_s(1, 0, 4); b.fmin(0, 0, 1); str_vreg(0, 12); b.b("lvm_loop")
    b.label("om_6")
    b.cmp_imm(14, 6, w=True); b.bcc("ne", "om_7")
    b.add_reg(0, 23, 13, lsl=2); b.ldr_s(0, 0, 0); b.ldr_s(1, 0, 4); b.fmax(0, 0, 1); str_vreg(0, 12); b.b("lvm_loop")
    b.label("om_7") # xorshift32 -> [0, 1)
    b.ldr_u(0, 24, LM_PRNG, w=True)
    b.lsl_imm(1, 0, 13, w=True); b.eor_reg(0, 0, 1, w=True)
    b.lsr_imm(1, 0, 17, w=True); b.eor_reg(0, 0, 1, w=True)
    b.lsl_imm(1, 0, 5, w=True);  b.eor_reg(0, 0, 1, w=True)
    b.str_u(0, 24, LM_PRNG, w=True)
    b.lsr_imm(0, 0, 8, w=True); b.scvtf_s_w(0, 0)
    b.load_f32(1, 1.0 / 16777216.0, tmp_w=1); b.fmul(0, 0, 1)
    str_vreg(0, 12); b.b("lvm_loop")

    # =========================================================================
    # 4) OP_SYS (0x18): 29 Native Engine / ECS / Jolt Physics / FPS / Light / HUD APIs!
    #    w13 = sys_id (0..28), x12 = arg/ret base ptr = x23 + (A << 2)!
    # =========================================================================
    b.label("op_sys")
    b.add_reg(12, 23, 12, lsl=2) # x12 = &R[A] (args & returns!)

    # Helper to load eid = clamp(int(R[A]), 0, n_ent-1) -> w0; jumps to lvm_loop if out of range!
    def load_valid_eid(out_reg=0):
        b.ldr_s(0, 12, 0); b.fcvtzs_w_s(out_reg, 0)
        b.cmp_imm(out_reg, 0, w=True); b.bcc("lt", "lvm_loop")
        b.mov_imm64(1, OFF_ECS_HDR); b.add_reg(1, 19, 1); b.ldr_u(1, 1, EH_N_ENT, w=True)
        b.cmp_reg(out_reg, 1, w=True); b.bcc("hs", "lvm_loop")

    # Binary-tree dispatch sys_id (w13: 0..33 -> max 5 compares vs 34 linear!)
    def emit_sys_tree(lo, hi, tag):
        if lo == hi:
            b.cmp_imm(13, lo, w=True); b.bcc("eq", f"sys_{lo}"); b.b("lvm_loop")
            return
        if hi - lo <= 3:
            for sid in range(lo, hi + 1):
                b.cmp_imm(13, sid, w=True); b.bcc("eq", f"sys_{sid}")
            b.b("lvm_loop")
            return
        mid = (lo + hi) // 2 + 1
        b.cmp_imm(13, mid, w=True); b.bcc("hs", f"sd_{tag}_hi")
        emit_sys_tree(lo, mid - 1, f"{tag}l")
        b.label(f"sd_{tag}_hi")
        emit_sys_tree(mid, hi, f"{tag}r")
    emit_sys_tree(0, 33, "r")

    # 0: ecs.count() -> n_entities
    b.label("sys_0")
    b.mov_imm64(0, OFF_ECS_HDR); b.add_reg(0, 19, 0); b.ldr_u(0, 0, EH_N_ENT, w=True)
    b.scvtf_s_w(0, 0); b.str_s(0, 12, 0); b.b("lvm_loop")

    # 1: ecs.get_mask(eid) -> comp_mask
    b.label("sys_1")
    load_valid_eid(0); add_comp_ptr(1, ECS_MASK, 0, sh=3); b.ldr_u(0, 1, 0, w=True)
    b.scvtf_s_w(0, 0); b.str_s(0, 12, 0); b.b("lvm_loop")

    # 2: ecs.get_flags(eid) -> body_flags
    b.label("sys_2")
    load_valid_eid(0); add_comp_ptr(1, ECS_MASK, 0, sh=3); b.ldr_u(0, 1, 4, w=True)
    b.scvtf_s_w(0, 0); b.str_s(0, 12, 0); b.b("lvm_loop")

    # 3: ecs.get_pos(eid) -> x, y, z
    b.label("sys_3")
    load_valid_eid(0); add_comp_ptr(1, ECS_POS, 0, sh=4)
    b.ldr_s(0, 1, 0); b.ldr_s(1, 1, 4); b.ldr_s(2, 1, 8)
    b.str_s(0, 12, 0); b.str_s(1, 12, 4); b.str_s(2, 12, 8); b.b("lvm_loop")

    # 4: ecs.set_pos(eid, x, y, z) -> updates ECS_POS, shifts AABB, syncs SoA broadphase & wakes!
    b.label("sys_4")
    load_valid_eid(0)
    add_comp_ptr(1, ECS_POS, 0, sh=4)
    b.ldr_s(3, 1, 0); b.ldr_s(4, 1, 4); b.ldr_s(5, 1, 8)   # old pos
    b.ldr_s(0, 12, 4); b.ldr_s(1, 12, 8); b.ldr_s(2, 12, 12) # new pos
    b.str_s(0, 1, 0); b.str_s(1, 1, 4); b.str_s(2, 1, 8)
    b.fsub(3, 0, 3); b.fsub(4, 1, 4); b.fsub(5, 2, 5)       # delta
    add_comp_ptr(1, ECS_AABB_MIN, 0, sh=4)
    b.ldr_s(6, 1, 0); b.fadd(6, 6, 3); b.str_s(6, 1, 0)
    b.ldr_s(6, 1, 4); b.fadd(6, 6, 4); b.str_s(6, 1, 4)
    b.ldr_s(6, 1, 8); b.fadd(6, 6, 5); b.str_s(6, 1, 8)
    add_comp_ptr(1, ECS_AABB_MAX, 0, sh=4)
    b.ldr_s(6, 1, 0); b.fadd(6, 6, 3); b.str_s(6, 1, 0)
    b.ldr_s(6, 1, 4); b.fadd(6, 6, 4); b.str_s(6, 1, 4)
    b.ldr_s(6, 1, 8); b.fadd(6, 6, 5); b.str_s(6, 1, 8)
    b.bl("ecs_sync_bp_aabb"); b.bl("ecs_wake_entity")
    b.b("lvm_loop")

    # 5: ecs.get_vel(eid) -> vx, vy, vz
    b.label("sys_5")
    load_valid_eid(0); add_comp_ptr(1, ECS_VEL, 0, sh=4)
    b.ldr_s(0, 1, 0); b.ldr_s(1, 1, 4); b.ldr_s(2, 1, 8)
    b.str_s(0, 12, 0); b.str_s(1, 12, 4); b.str_s(2, 12, 8); b.b("lvm_loop")

    # 6: ecs.set_vel(eid, vx, vy, vz)
    b.label("sys_6")
    load_valid_eid(0); add_comp_ptr(1, ECS_VEL, 0, sh=4)
    b.ldr_s(0, 12, 4); b.ldr_s(1, 12, 8); b.ldr_s(2, 12, 12)
    b.str_s(0, 1, 0); b.str_s(1, 1, 4); b.str_s(2, 1, 8)
    b.bl("ecs_wake_entity"); b.b("lvm_loop")

    # 7: ecs.get_angvel(eid) -> wx, wy, wz
    b.label("sys_7")
    load_valid_eid(0); add_comp_ptr(1, ECS_ANGVEL, 0, sh=4)
    b.ldr_s(0, 1, 0); b.ldr_s(1, 1, 4); b.ldr_s(2, 1, 8)
    b.str_s(0, 12, 0); b.str_s(1, 12, 4); b.str_s(2, 12, 8); b.b("lvm_loop")

    # 8: ecs.set_angvel(eid, wx, wy, wz)
    b.label("sys_8")
    load_valid_eid(0); add_comp_ptr(1, ECS_ANGVEL, 0, sh=4)
    b.ldr_s(0, 12, 4); b.ldr_s(1, 12, 8); b.ldr_s(2, 12, 12)
    b.str_s(0, 1, 0); b.str_s(1, 1, 4); b.str_s(2, 1, 8)
    b.bl("ecs_wake_entity"); b.b("lvm_loop")

    # 9: ecs.set_rot_y(eid, yaw_rad) -> quat(0, sin(y/2), 0, cos(y/2))
    b.label("sys_9")
    load_valid_eid(2)
    b.ldr_s(0, 12, 4); b.load_f32(1, 0.5, tmp_w=0); b.fmul(0, 0, 1)
    b.stp_pre(2, 12, 31, -16); b.bl("fast_sincos"); b.ldp_post(2, 12, 31, 16)
    add_comp_ptr(3, ECS_ROT, 2, sh=4)
    b.str_u(31, 3, 0, w=True); b.str_s(0, 3, 4); b.str_u(31, 3, 8, w=True); b.str_s(1, 3, 12)
    b.mov(0, 2, w=True); b.bl("ecs_wake_entity")
    b.b("lvm_loop")

    # 10: ecs.reset_entity(eid) -> restores single entity from pristine OFF_ECS_RAW[eid]!
    b.label("sys_10")
    load_valid_eid(2)
    b.mov_imm64(3, OFF_ECS_RAW + 32); b.add_reg(3, 19, 3)
    b.movz(4, 112, w=True); b.mul(4, 2, 4); b.add_reg(3, 3, 4) # &raw_rec[eid]
    b.ldr_q(0, 3, 16); add_comp_ptr(4, ECS_POS, 2, sh=4);      b.str_q(0, 4, 0)
    add_comp_ptr(4, ECS_PREV_POS, 2, sh=4);                    b.str_q(0, 4, 0)
    b.ldr_q(0, 3, 32); add_comp_ptr(4, ECS_ROT, 2, sh=4);      b.str_q(0, 4, 0)
    add_comp_ptr(4, ECS_PREV_ROT, 2, sh=4);                    b.str_q(0, 4, 0)
    b.ldr_q(0, 3, 48); add_comp_ptr(4, ECS_VEL, 2, sh=4);      b.str_q(0, 4, 0)
    b.ldr_q(0, 3, 64); add_comp_ptr(4, ECS_ANGVEL, 2, sh=4);   b.str_q(0, 4, 0)
    b.mov(0, 2, w=True); b.bl("ecs_wake_entity")
    b.movz(0, 0, w=True); b.bl("ecs_rebuild_mats_aabbs")
    b.b("lvm_loop")

    # 11: ecs.reset_all()
    b.label("sys_11")
    b.movz(0, 0, w=True); b.bl("ecs_load_from_raw"); b.b("lvm_loop")

    # 12: phys.apply_impulse(eid, jx, jy, jz, rx, ry, rz)
    b.label("sys_12")
    load_valid_eid(0)
    b.ldr_s(0, 12, 4);  b.ldr_s(1, 12, 8);  b.ldr_s(2, 12, 12)
    b.ldr_s(3, 12, 16); b.ldr_s(4, 12, 20); b.ldr_s(5, 12, 24)
    b.bl("ecs_apply_impulse_wake")
    b.b("lvm_loop")

    # 13: phys.explode(cx, cy, cz, radius, strength) -> radial 3D Jolt shockwave!
    b.label("sys_13")
    b.ldr_s(16, 12, 0); b.ldr_s(17, 12, 4); b.ldr_s(18, 12, 8)  # center
    b.ldr_s(19, 12, 12); b.ldr_s(20, 12, 16)                    # radius, strength
    b.fmul(21, 19, 19)                                          # r^2
    b.mov_imm64(10, OFF_ECS_HDR); b.add_reg(10, 19, 10)
    b.ldr_u(11, 10, EH_N_ENT, w=True) # n_entities
    b.movz(13, 0) # e = 0..n-1
    b.label("s13_lp")
    b.cmp_reg(13, 11); b.bcc("hs", "lvm_loop")
    add_comp_ptr(1, ECS_VEL, 13, sh=4); b.ldr_s(0, 1, 12); b.fcmp_zero(0); b.bcc("le", "s13_n")
    add_comp_ptr(1, ECS_POS, 13, sh=4)
    b.ldr_s(0, 1, 0); b.fsub(0, 0, 16) # dx
    b.ldr_s(1, 1, 4); b.fsub(1, 1, 17) # dy
    b.ldr_s(2, 1, 8); b.fsub(2, 2, 18) # dz
    b.fmul(3, 0, 0); b.fmadd(3, 1, 1, 3); b.fmadd(3, 2, 2, 3) # dist2
    b.fcmp(3, 21); b.bcc("ge", "s13_n")
    b.load_f32(4, 0.04, tmp_w=1); b.fadd(3, 3, 4)
    b.fast_rsqrt(4, 3, 5)             # inv_dist
    b.fmul(5, 3, 4)                   # dist
    b.fdiv(5, 5, 19); b.load_f32(6, 1.0, tmp_w=1); b.fsub(5, 6, 5) # falloff = 1 - dist/R
    b.fmul(5, 5, 20)                  # mag = falloff * strength
    b.fmul(4, 4, 5)                   # mag / dist
    b.fmul(0, 0, 4)                   # Jx
    b.fmul(1, 1, 4); b.load_f32(6, 3.8, tmp_w=1); b.fadd(1, 1, 6) # Jy + upward pop!
    b.fmul(2, 2, 4)                   # Jz
    b.load_f32(3, 0.16, tmp_w=1); b.load_f32(4, -0.22, tmp_w=1); b.load_f32(5, 0.14, tmp_w=1)
    b.mov(0, 13); b.bl("ecs_apply_impulse_wake")
    b.label("s13_n")
    b.add_imm(13, 13, 1); b.b("s13_lp")

    # 14: phys.set_gravity(gy) -> wakes all sleeping dynamic bodies so gravity changes take instant effect!
    b.label("sys_14")
    b.ldr_s(0, 12, 0)
    b.mov_imm64(1, OFF_ECS_HDR); b.add_reg(1, 19, 1); b.str_s(0, 1, EH_GRAV_Y)
    b.bl("ecs_wake_all"); b.b("lvm_loop")

    # 15: phys.raycast(impulse) -> eid, hx, hy, hz, is_target (-1 if miss; pure engine physics primitive!)
    b.label("sys_15")
    b.ldr_s(0, 12, 0)
    b.stp_pre(12, 28, 31, -16); b.bl("ecs_fire_raycast"); b.ldp_post(12, 28, 31, 16)
    st_ldr(0, ST_LAST_HIT_ID, w=True)
    b.scvtf_s_w(0, 0); b.str_s(0, 12, 0) # ret0 = eid (-1 if miss)
    st_ldr_s(1, ST_HIT_X); b.str_s(1, 12, 4)
    st_ldr_s(1, ST_HIT_Y); b.str_s(1, 12, 8)
    st_ldr_s(1, ST_HIT_Z); b.str_s(1, 12, 12)
    b.load_f32(1, 0.0, tmp_w=1)
    b.movn(2, 0, w=True); b.cmp_reg(0, 2, w=True); b.bcc("eq", "s15_ret")
    add_comp_ptr(2, ECS_MASK, 0, sh=3); b.ldr_u(2, 2, 0, w=True)
    b.lsr_imm(2, 2, 4, w=True); b.movz(3, 1, w=True); b.and_reg(2, 2, 3, w=True)
    b.scvtf_s_w(1, 2)
    b.label("s15_ret")
    b.str_s(1, 12, 16) # ret4 = is_target (0 or 1)
    b.b("lvm_loop")

    # 16: fps.get_pos() -> px, py, pz
    b.label("sys_16")
    st_ldr_s(0, ST_PLR_X); st_ldr_s(1, ST_PLR_Y); st_ldr_s(2, ST_PLR_Z)
    b.str_s(0, 12, 0); b.str_s(1, 12, 4); b.str_s(2, 12, 8); b.b("lvm_loop")

    # 17: fps.set_pos(px, py, pz)
    b.label("sys_17")
    b.ldr_s(0, 12, 0); b.ldr_s(1, 12, 4); b.ldr_s(2, 12, 8)
    st_str_s(0, ST_PLR_X); st_str_s(1, ST_PLR_Y); st_str_s(2, ST_PLR_Z); b.b("lvm_loop")

    # 18: fps.get_look() -> yaw, pitch
    b.label("sys_18")
    st_ldr_s(0, ST_CAM_YAW); st_ldr_s(1, ST_CAM_PITCH)
    b.str_s(0, 12, 0); b.str_s(1, 12, 4); b.b("lvm_loop")

    # 19: fps.set_look(yaw, pitch)
    b.label("sys_19")
    b.ldr_s(0, 12, 0); b.ldr_s(1, 12, 4)
    st_str_s(0, ST_CAM_YAW); st_str_s(1, ST_CAM_PITCH); b.b("lvm_loop")

    # 20: fps.set_recoil(pitch_kick)
    b.label("sys_20")
    b.ldr_s(1, 12, 0); st_ldr_s(0, ST_CAM_PITCH); b.fsub(0, 0, 1); st_str_s(0, ST_CAM_PITCH); b.b("lvm_loop")

    # 21: fps.trigger_muzzle(dur)
    b.label("sys_21")
    b.ldr_s(0, 12, 0); st_str_s(0, ST_MUZZLE_T); st_str_s(0, ST_MUZZLE_MAX)
    b.bl("bump_muzzle_seed")
    b.movz(0, 3, w=True); st_str(0, ST_ACTION_CLIP, w=True)
    b.load_f32(0, 0.0, tmp_w=0); st_str_s(0, ST_ACTION_T); b.b("lvm_loop")

    # 22: fps.jump(vy)
    b.label("sys_22")
    b.ldr_s(0, 12, 0); st_str_s(0, ST_PLR_VY); st_str(31, ST_PLR_GND, w=True); b.b("lvm_loop")

    # 23: fps.is_key_down(bit) -> 0/1
    b.label("sys_23")
    b.ldr_s(0, 12, 0); b.fcvtzs_w_s(0, 0)
    b.movz(1, 1, w=True); b.lsl_reg(1, 1, 0, w=True)
    st_ldr(2, ST_KEY_MASK, w=True); b.and_reg(2, 2, 1, w=True)
    b.load_f32(0, 1.0, tmp_w=0); b.load_f32(1, 0.0, tmp_w=0)
    b.cmp_imm(2, 0, w=True); b.fcsel(0, 0, 1, 1); b.str_s(0, 12, 0); b.b("lvm_loop")

    # 24: light.set_pos(idx, x, y, z, radius) -> LUA_LIGHT_OV[idx]
    b.label("sys_24")
    b.ldr_s(0, 12, 0); b.fcvtzs_w_s(0, 0)
    b.cmp_imm(0, 5, w=True); b.bcc("hi", "lvm_loop")
    b.movz(1, 48, w=True); b.mul(0, 0, 1); b.movz(1, LUA_LIGHT_OV); b.add_reg(1, 24, 1); b.add_reg(1, 1, 0)
    b.movz(2, 1, w=True); b.str_u(2, 1, 0, w=True)
    b.ldr_s(0, 12, 4);  b.str_s(0, 1, 4)
    b.ldr_s(0, 12, 8);  b.str_s(0, 1, 8)
    b.ldr_s(0, 12, 12); b.str_s(0, 1, 12)
    b.ldr_s(0, 12, 16); b.str_s(0, 1, 16)
    b.b("lvm_loop")

    # 25: light.set_color(idx, r, g, b) -> LUA_LIGHT_OV[idx]
    b.label("sys_25")
    b.ldr_s(0, 12, 0); b.fcvtzs_w_s(0, 0)
    b.cmp_imm(0, 5, w=True); b.bcc("hi", "lvm_loop")
    b.movz(1, 48, w=True); b.mul(0, 0, 1); b.movz(1, LUA_LIGHT_OV); b.add_reg(1, 24, 1); b.add_reg(1, 1, 0)
    b.movz(2, 1, w=True); b.str_u(2, 1, 20, w=True)
    b.ldr_s(0, 12, 4);  b.str_s(0, 1, 24)
    b.ldr_s(0, 12, 8);  b.str_s(0, 1, 28)
    b.ldr_s(0, 12, 12); b.str_s(0, 1, 32)
    b.b("lvm_loop")

    # 26: light.spark(x, y, z, dur)
    b.label("sys_26")
    b.ldr_s(0, 12, 0); st_str_s(0, ST_HIT_X)
    b.ldr_s(0, 12, 4); st_str_s(0, ST_HIT_Y)
    b.ldr_s(0, 12, 8); st_str_s(0, ST_HIT_Z)
    b.ldr_s(0, 12, 12); st_str_s(0, ST_HIT_SPARK_T); b.b("lvm_loop")

    # 27: hud.set_score(score, combo) -> updates score & immediately refreshes top-right HUD string!
    b.label("sys_27")
    b.ldr_s(0, 12, 0); b.fcvtzs_w_s(0, 0); st_str(0, ST_HUD_SCORE, w=True)
    b.ldr_s(0, 12, 4); b.fcvtzs_w_s(0, 0); st_str(0, ST_HUD_COMBO, w=True)
    st_ldr(0, ST_LAST_FPS); st_ldr(1, ST_LAST_MS)
    b.cbz(0, "lvm_loop")
    b.bl("format_hud_str")
    b.b("lvm_loop")

    # 28: hud.set_mode(mode)
    b.label("sys_28")
    b.ldr_s(0, 12, 0); b.fcvtzs_w_s(0, 0); st_str(0, ST_HUD_MODE, w=True)
    b.b("lvm_loop")

    # 29: fps.set_clip(clip_id: 0=Idle, 1=Walk, 2=Run)
    b.label("sys_29")
    b.ldr_s(0, 12, 0); b.fcvtzs_w_s(0, 0); st_str(0, ST_SKEL_CLIP, w=True)
    b.b("lvm_loop")

    # 30: fps.play_action(clip_id: 3=Fire, 4=Reload, dur_s)
    b.label("sys_30")
    b.ldr_s(0, 12, 0); b.fcvtzs_w_s(0, 0); st_str(0, ST_ACTION_CLIP, w=True)
    b.load_f32(0, 0.0, tmp_w=0); st_str_s(0, ST_ACTION_T)
    b.b("lvm_loop")

    # 31: fps.is_grounded() -> 0 or 1
    b.label("sys_31")
    st_ldr(0, ST_PLR_GND, w=True); b.scvtf_s_w(0, 0); b.str_s(0, 12, 0)
    b.b("lvm_loop")

    # 32: fps.move_collide(dx, dz, crouch_01, dt) -> applies XZ motion + arena clamp + capsule collision & gravity!
    b.label("sys_32")
    b.ldr_s(1, 12, 0); b.ldr_s(2, 12, 4) # dx, dz
    st_ldr_s(3, ST_PLR_X); b.fadd(3, 3, 1)
    b.load_f32(4, -13.5, tmp_w=0); b.fmax(3, 3, 4); b.load_f32(4, 13.5, tmp_w=0); b.fmin(3, 3, 4); st_str_s(3, ST_PLR_X)
    st_ldr_s(3, ST_PLR_Z); b.fadd(3, 3, 2)
    b.load_f32(4, -9.5, tmp_w=0); b.fmax(3, 3, 4); b.load_f32(4, 23.0, tmp_w=0); b.fmin(3, 3, 4); st_str_s(3, ST_PLR_Z)
    b.ldr_s(3, 12, 8); b.fcvtzs_w_s(0, 3) # crouch_01
    b.movz(5, 0, w=True); b.movz(1, 2048, w=True); b.cmp_imm(0, 0, w=True); b.csel(5, 1, 5, 1, w=True)
    b.ldr_s(0, 12, 12) # dt -> s0
    b.stp_pre(12, 28, 31, -16); b.bl("ecs_player_collide"); b.ldp_post(12, 28, 31, 16)
    b.b("lvm_loop")

    # 33: fps.get_action() -> active ST_ACTION_CLIP (0=none, 3=Fire, 4=Reload)
    b.label("sys_33")
    st_ldr(0, ST_ACTION_CLIP, w=True); b.scvtf_s_w(0, 0); b.str_s(0, 12, 0)
    b.b("lvm_loop")

    b.label("lvm_exit")
    b.ldp_post(26, 28, 31, 16)
    b.ldp_post(24, 25, 31, 16)
    b.ldp_post(22, 23, 31, 16)
    b.ldp_post(20, 21, 31, 16)
    b.ldp_post(29, 30, 31, 16); b.ret()
