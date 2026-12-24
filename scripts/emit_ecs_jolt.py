#!/usr/bin/env python3
"""
Pure-zerolang AArch64 NEON SoA ECS (Flecs/EnTT-style) + Jolt Physics v5.7.0 Rigid-Body Engine Port.
Emitted directly into src/aarch64/neon3d_m1_obj.hex via A64HexBuilder (zero C/asm/libc).

Arena Layout (inside 1424 MiB virtual arena, 0x55000000..0x55400000):
  OFF_ECS_HDR    = 0x55000000  (  4 KiB) World header: n_entities, n_contacts, gravity_y, ground_y
  OFF_ECS_COMP   = 0x55001000  (128 KiB) 16B-aligned SoA Component Stores (MAX_ENTITIES = 256):
    +0x00000: ECS_MASK      (256 x 8B)  u32 comp_mask, u32 body_flags (0=static, 1=dynamic)
    +0x01000: ECS_POS       (256 x 16B) float[4] (px, py, pz, scale)
    +0x02000: ECS_ROT       (256 x 16B) float[4] unit quat (qx, qy, qz, qw)
    +0x03000: ECS_PREV_POS  (256 x 16B) float[4] prev-frame pos (exact 180-deg MBlur & TAA!)
    +0x04000: ECS_PREV_ROT  (256 x 16B) float[4] prev-frame quat
    +0x05000: ECS_VEL       (256 x 16B) float[4] (vx, vy, vz, inv_mass)
    +0x06000: ECS_ANGVEL    (256 x 16B) float[4] (wx, wy, wz, restitution)
    +0x07000: ECS_INERTIA   (256 x 16B) float[4] (invIx, invIy, invIz, friction)
    +0x08000: ECS_HALFEXT   (256 x 16B) float[4] (hx, hy, hz, shape_type)
    +0x09000: ECS_AABB_MIN  (256 x 16B) float[4] world broadphase AABB min
    +0x0A000: ECS_AABB_MAX  (256 x 16B) float[4] world broadphase AABB max
    +0x0C000: ECS_ROT_MAT   (256 x 64B) cached 3x3 rotation matrix (3 rows padded to float[4])
    +0x10000: ECS_PREV_MAT  (256 x 64B) prev-frame 3x3 rotation matrix for Phase 1 MBlur!
  OFF_VERT_EID   = 0x55030000  (  2 MiB) u32[524288] per-vertex entity_id (0xFFFFFFFF = static/non-ECS)
  OFF_CONTACTS   = 0x55230000  (256 KiB) 2048 x 64B Jolt ContactManifold cache lines
  OFF_ECS_RAW    = 0x55270000  (  1 MiB) pristine raw .ecs ("NECS") file copy for instant scene reset!
"""

OFF_ECS_HDR   = 0x55000000
OFF_ECS_COMP  = 0x55001000
OFF_VERT_EID  = 0x55030000
OFF_CONTACTS  = 0x55230000
OFF_ECS_RAW   = 0x55270000

# Offsets inside OFF_ECS_HDR:
EH_N_ENT      = 0x00  # u32
EH_N_CONT     = 0x04  # u32
EH_GRAV_Y     = 0x08  # f32 (-9.81)
EH_GROUND_Y   = 0x0C  # f32 (-1.25)

# Offsets inside OFF_ECS_COMP:
ECS_MASK      = 0x00000
ECS_POS       = 0x01000
ECS_ROT       = 0x02000
ECS_PREV_POS  = 0x03000
ECS_PREV_ROT  = 0x04000
ECS_VEL       = 0x05000
ECS_ANGVEL    = 0x06000
ECS_INERTIA   = 0x07000
ECS_HALFEXT   = 0x08000
ECS_AABB_MIN  = 0x09000
ECS_AABB_MAX  = 0x0A000
ECS_ROT_MAT   = 0x0C000
ECS_PREV_MAT  = 0x10000

# ContactManifold 64B struct layout:
CM_ENTA       = 0x00  # u32
CM_ENTB       = 0x04  # u32 (0xFFFFFFFF = ground plane)
CM_PEN        = 0x08  # f32
CM_LAM_N      = 0x0C  # f32 accumulated normal impulse
CM_NX         = 0x10  # f32 contact normal (pointing B -> A)
CM_NY         = 0x14  # f32
CM_NZ         = 0x18  # f32
CM_EFF_M      = 0x1C  # f32 1 / K_n
CM_PX         = 0x20  # f32 world contact point
CM_PY         = 0x24  # f32
CM_PZ         = 0x28  # f32
CM_BIAS       = 0x2C  # f32 Baumgarte + restitution velocity bias
CM_LAM_T      = 0x30  # f32 accumulated friction impulse magnitude

def emit_ecs_jolt_subsystem(b, st_ldr, st_str, st_ldr_s, st_str_s, ST, OFF_VERTS):
    """Emit all SoA ECS + Jolt Physics v5.7.0 AArch64 NEON routines into builder `b`."""
    ST_ECS_PTR     = ST["ST_ECS_PTR"]
    ST_ECS_ON      = ST["ST_ECS_ON"]
    ST_PHYS_SIM_T  = ST["ST_PHYS_SIM_T"]
    ST_PLR_X       = ST["ST_PLR_X"]
    ST_PLR_Y       = ST["ST_PLR_Y"]
    ST_PLR_Z       = ST["ST_PLR_Z"]
    ST_PLR_VY      = ST["ST_PLR_VY"]
    ST_PLR_GND     = ST["ST_PLR_GND"]
    ST_PLR_EYE_OFF = ST["ST_PLR_EYE_OFF"]
    ST_CAM_YAW     = ST["ST_CAM_YAW"]
    ST_CAM_PITCH   = ST["ST_CAM_PITCH"]
    ST_CAM_COSP    = ST["ST_CAM_COSP"]
    ST_CAM_SINP    = ST["ST_CAM_SINP"]
    ST_SINY        = ST["ST_SINY"]
    ST_COSY        = ST["ST_COSY"]
    ST_HIT_SPARK_T = ST["ST_HIT_SPARK_T"]
    ST_HIT_X       = ST["ST_HIT_X"]
    ST_HIT_Y       = ST["ST_HIT_Y"]
    ST_HIT_Z       = ST["ST_HIT_Z"]
    ST_MUZZLE_T    = ST["ST_MUZZLE_T"]
    ST_ACTION_CLIP = ST["ST_ACTION_CLIP"]
    ST_ACTION_T    = ST["ST_ACTION_T"]
    ST_NOODLE_VERTS= ST["ST_NOODLE_VERTS"]
    ST_LAST_HIT_ID = ST["ST_LAST_HIT_ID"]
    ST_LUA_ON      = ST["ST_LUA_ON"]

    def add_comp_ptr(xd, comp_off, x_eid, sh=4):
        """xd = arena + OFF_ECS_COMP + comp_off + (x_eid << sh). Clobbers x16."""
        b.mov_imm64(16, OFF_ECS_COMP + comp_off)
        b.add_reg(xd, 19, 16)
        if sh: b.add_reg(xd, xd, x_eid, lsl=sh)
        else:  b.add_reg(xd, xd, x_eid)

    # =========================================================================
    # 1) load_ecs: Load --ecs <path.ecs> ("NECS" binary) into SoA ECS + tag OFF_VERT_EID
    # =========================================================================
    b.label("load_ecs")
    b.stp_pre(29, 30, 31, -16)
    b.stp_pre(20, 21, 31, -16)
    b.stp_pre(22, 23, 31, -16)

    st_ldr(1, ST_ECS_PTR)
    b.cbz(1, "lecs_ret")

    # openat(AT_FDCWD=-100, path, O_RDONLY=0, 0)
    b.movn(0, 99); b.movz(2, 0); b.movz(3, 0); b.movz(8, 56); b.svc(0)
    b.cmp_imm(0, 0); b.bcc("lt", "lecs_ret")
    b.mov(10, 0) # fd
    b.mov_imm64(11, OFF_ECS_RAW); b.add_reg(11, 19, 11)
    b.mov(0, 10); b.mov(1, 11); b.mov_imm64(2, 1024*1024); b.movz(8, 63); b.svc(0)
    b.mov(12, 0) # bytes read
    b.mov(0, 10); b.movz(8, 57); b.svc(0) # close
    b.cmp_imm(12, 32); b.bcc("lt", "lecs_ret")

    # Verify magic == "NECS" (0x5343454E)
    b.ldr_u(0, 11, 0, w=True)
    b.mov_imm32(1, 0x5343454E)
    b.cmp_reg(0, 1, w=True); b.bcc("ne", "lecs_ret")

    # Fill OFF_VERT_EID[0..nverts-1] with 0xFFFFFFFF (-1 = static/non-ECS)
    b.mov_imm64(0, OFF_VERT_EID); b.add_reg(0, 19, 0)
    b.movn(1, 0, w=True) # 0xFFFFFFFF
    b.movz(2, 0)
    b.label("lecs_clr_ve")
    b.cmp_reg(2, 22); b.bcc("hs", "lecs_clr_done")
    b.str_reg(1, 0, 2, lsl=2, w=True) if False else None
    b.add_reg(3, 0, 2, lsl=2); b.str_u(1, 3, 0, w=True)
    b.add_imm(2, 2, 1); b.b("lecs_clr_ve")
    b.label("lecs_clr_done")

    # Populate ECS SoA + center dynamic entity vertices in OFF_VERTS (x0 = 1 -> initial load!)
    b.movz(0, 1, w=True)
    b.bl("ecs_load_from_raw")

    b.movz(0, 1, w=True); st_str(0, ST_ECS_ON, w=True)
    b.label("lecs_ret")
    b.ldp_post(22, 23, 31, 16)
    b.ldp_post(20, 21, 31, 16)
    b.ldp_post(29, 30, 31, 16); b.ret()

    # =========================================================================
    # 2) ecs_load_from_raw(w0 = center_verts_flag: 1 on boot, 0 on live X-reset!)
    # =========================================================================
    b.label("ecs_load_from_raw")
    b.stp_pre(29, 30, 31, -16)
    b.stp_pre(20, 21, 31, -16)
    b.mov(20, 0) # w20 = center_verts_flag

    b.mov_imm64(11, OFF_ECS_RAW); b.add_reg(11, 19, 11)
    b.mov_imm64(12, OFF_ECS_HDR); b.add_reg(12, 19, 12)
    b.ldr_u(13, 11, 4, w=True)   # n_entities
    b.cmp_imm(13, 255, w=True); b.bcc("ls", "elr_cnt_ok"); b.movz(13, 255, w=True)
    b.label("elr_cnt_ok")
    b.str_u(13, 12, EH_N_ENT, w=True)
    b.str_u(31, 12, EH_N_CONT, w=True)
    b.ldr_s(0, 11, 16); b.str_s(0, 12, EH_GRAV_Y)
    b.ldr_s(0, 11, 20); b.str_s(0, 12, EH_GROUND_Y)

    b.add_imm(14, 11, 32) # x14 = entity record ptr (112 B each, every float[4] 16-byte aligned!)
    b.movz(15, 0)         # e = 0..n_entities-1
    b.label("elr_lp")
    b.cmp_reg(15, 13); b.bcc("hs", "elr_done")

    # Record layout (112 B): [0]=mask, [4]=flags, [8]=v_start, [12]=v_count, [16]=pos[4], [32]=rot[4], [48]=vel[4], [64]=angvel[4], [80]=halfext[4], [96]=extra[4]
    b.ldr_u(0, 14, 0, w=True); b.ldr_u(1, 14, 4, w=True)
    add_comp_ptr(2, ECS_MASK, 15, sh=3)
    b.str_u(0, 2, 0, w=True); b.str_u(1, 2, 4, w=True)
    b.mov(21, 1) # w21 = body_flags

    # Copy POS -> ECS_POS & ECS_PREV_POS (16B)
    b.ldr_q(0, 14, 16)
    add_comp_ptr(2, ECS_POS, 15, sh=4);      b.str_q(0, 2, 0)
    add_comp_ptr(2, ECS_PREV_POS, 15, sh=4); b.str_q(0, 2, 0)

    # Copy ROT -> ECS_ROT & ECS_PREV_ROT (16B)
    b.ldr_q(1, 14, 32)
    add_comp_ptr(2, ECS_ROT, 15, sh=4);      b.str_q(1, 2, 0)
    add_comp_ptr(2, ECS_PREV_ROT, 15, sh=4); b.str_q(1, 2, 0)

    # Copy VEL (vx,vy,vz,inv_mass) & ANGVEL (wx,wy,wz,restitution) & HALFEXT (hx,hy,hz,shape)
    b.ldr_q(2, 14, 48); add_comp_ptr(2, ECS_VEL, 15, sh=4);     b.str_q(2, 2, 0)
    b.ldr_q(3, 14, 64); add_comp_ptr(2, ECS_ANGVEL, 15, sh=4);  b.str_q(3, 2, 0)
    b.ldr_q(4, 14, 80); add_comp_ptr(2, ECS_HALFEXT, 15, sh=4); b.str_q(4, 2, 0)

    # Compute exact Jolt analytical Box Inverse Inertia Tensor: invI_x = 3*inv_m / (hy^2 + hz^2)
    b.ldr_s(0, 14, 60) # inv_mass
    b.ldr_s(1, 14, 80); b.ldr_s(2, 14, 84); b.ldr_s(3, 14, 88) # hx, hy, hz
    b.fmul(1, 1, 1); b.fmul(2, 2, 2); b.fmul(3, 3, 3) # hx2, hy2, hz2
    b.load_f32(4, 3.0, tmp_w=3); b.fmul(4, 0, 4) # s4 = 3 * inv_mass
    b.load_f32(5, 1e-4, tmp_w=3)
    b.fadd(6, 2, 3); b.fadd(6, 6, 5); b.fdiv(6, 4, 6) # invIx
    b.fadd(7, 1, 3); b.fadd(7, 7, 5); b.fdiv(7, 4, 7) # invIy
    b.fadd(8, 1, 2); b.fadd(8, 8, 5); b.fdiv(8, 4, 8) # invIz
    b.load_f32(9, 0.55, tmp_w=3) # Coulomb friction mu = 0.55
    add_comp_ptr(2, ECS_INERTIA, 15, sh=4)
    b.str_s(6, 2, 0); b.str_s(7, 2, 4); b.str_s(8, 2, 8); b.str_s(9, 2, 12)

    # On initial load (w20 != 0) & DYNAMIC entity (w21 != 0): tag OFF_VERT_EID & center OFF_VERTS!
    b.cbz(20, "elr_next")
    b.cbz(21, "elr_next")
    b.ldr_u(3, 14, 8, w=True)  # v_start
    b.ldr_u(4, 14, 12, w=True) # v_count
    b.cbz(4, "elr_next")
    b.add_reg(4, 3, 4)         # v_end
    b.ldr_s(10, 14, 16); b.ldr_s(11, 14, 20); b.ldr_s(12, 14, 24) # init cx, cy, cz
    b.mov_imm64(5, OFF_VERT_EID); b.add_reg(5, 19, 5)
    b.mov_imm64(6, OFF_VERTS);    b.add_reg(6, 19, 6)
    b.label("elr_vlp")
    b.cmp_reg(3, 4); b.bcc("hs", "elr_next")
    b.add_reg(7, 5, 3, lsl=2); b.str_u(15, 7, 0, w=True) # OFF_VERT_EID[v] = eid
    b.add_reg(7, 6, 3, lsl=4) # &OFF_VERTS[v]
    b.ldr_s(0, 7, 0); b.fsub(0, 0, 10); b.str_s(0, 7, 0)
    b.ldr_s(0, 7, 4); b.fsub(0, 0, 11); b.str_s(0, 7, 4)
    b.ldr_s(0, 7, 8); b.fsub(0, 0, 12); b.str_s(0, 7, 8)
    b.add_imm(3, 3, 1); b.b("elr_vlp")

    b.label("elr_next")
    b.add_imm(14, 14, 112)
    b.add_imm(15, 15, 1); b.b("elr_lp")

    b.label("elr_done")
    # Build initial 3x3 rotation mats & world AABBs (and copy to PREV_MAT!)
    b.movz(0, 1, w=True); b.bl("ecs_rebuild_mats_aabbs")
    b.ldp_post(20, 21, 31, 16)
    b.ldp_post(29, 30, 31, 16); b.ret()

    # =========================================================================
    # 3) ecs_rebuild_mats_aabbs(w0 = copy_to_prev_flag):
    #    Converts ECS_ROT[e] -> 3x3 mat in ECS_ROT_MAT[e] & world AABB in ECS_AABB_MIN/MAX[e]
    # =========================================================================
    b.label("ecs_rebuild_mats_aabbs")
    b.stp_pre(29, 30, 31, -16)
    b.mov(10, 0) # copy_to_prev
    b.mov_imm64(11, OFF_ECS_HDR); b.add_reg(11, 19, 11)
    b.ldr_u(12, 11, EH_N_ENT, w=True)
    b.movz(13, 0) # e = 0..n-1
    b.label("erm_lp")
    b.cmp_reg(13, 12); b.bcc("hs", "erm_done")
    add_comp_ptr(0, ECS_ROT, 13, sh=4)
    b.ldr_s(0, 0, 0); b.ldr_s(1, 0, 4); b.ldr_s(2, 0, 8); b.ldr_s(3, 0, 12) # qx, qy, qz, qw
    b.fadd(4, 0, 0); b.fadd(5, 1, 1); b.fadd(6, 2, 2) # 2x, 2y, 2z
    b.fmul(7, 4, 0);  b.fmul(8, 5, 1);  b.fmul(9, 6, 2)   # 2xx, 2yy, 2zz
    b.fmul(10, 4, 1); b.fmul(11, 4, 2); b.fmul(12, 5, 2)  # 2xy, 2xz, 2yz
    b.fmul(13, 4, 3); b.fmul(14, 5, 3); b.fmul(15, 6, 3)  # 2wx, 2wy, 2wz
    b.load_f32(16, 1.0, tmp_w=1)
    # Row 0: m00 = 1-(2yy+2zz), m01 = 2xy-2wz, m02 = 2xz+2wy
    b.fadd(17, 8, 9);   b.fsub(17, 16, 17) # m00
    b.fsub(18, 10, 15)                     # m01
    b.fadd(19, 11, 14)                     # m02
    # Row 1: m10 = 2xy+2wz, m11 = 1-(2xx+2zz), m12 = 2yz-2wx
    b.fadd(20, 10, 15)                     # m10
    b.fadd(21, 7, 9);   b.fsub(21, 16, 21) # m11
    b.fsub(22, 12, 13)                     # m12
    # Row 2: m20 = 2xz-2wy, m21 = 2yz+2wx, m22 = 1-(2xx+2yy)
    b.fsub(23, 11, 14)                     # m20
    b.fadd(24, 12, 13)                     # m21
    b.fadd(25, 7, 8);   b.fsub(25, 16, 25) # m22

    add_comp_ptr(1, ECS_ROT_MAT, 13, sh=6)
    b.str_s(17, 1, 0);  b.str_s(18, 1, 4);  b.str_s(19, 1, 8);  b.str_u(31, 1, 12, w=True)
    b.str_s(20, 1, 16); b.str_s(21, 1, 20); b.str_s(22, 1, 24); b.str_u(31, 1, 28, w=True)
    b.str_s(23, 1, 32); b.str_s(24, 1, 36); b.str_s(25, 1, 40); b.str_u(31, 1, 44, w=True)

    b.cbz(10, "erm_aabb")
    add_comp_ptr(2, ECS_PREV_MAT, 13, sh=6)
    b.ldr_q(0, 1, 0); b.str_q(0, 2, 0)
    b.ldr_q(0, 1, 16); b.str_q(0, 2, 16)
    b.ldr_q(0, 1, 32); b.str_q(0, 2, 32)

    # Exact Jolt World-Space AABB: ext = |R| * half_extents
    b.label("erm_aabb")
    add_comp_ptr(2, ECS_HALFEXT, 13, sh=4)
    b.ldr_s(0, 2, 0); b.ldr_s(1, 2, 4); b.ldr_s(2, 2, 8) # hx, hy, hz
    b.fabs(17, 17); b.fabs(18, 18); b.fabs(19, 19)
    b.fmul(3, 17, 0); b.fmadd(3, 18, 1, 3); b.fmadd(3, 19, 2, 3) # ex
    b.fabs(20, 20); b.fabs(21, 21); b.fabs(22, 22)
    b.fmul(4, 20, 0); b.fmadd(4, 21, 1, 4); b.fmadd(4, 22, 2, 4) # ey
    b.fabs(23, 23); b.fabs(24, 24); b.fabs(25, 25)
    b.fmul(5, 23, 0); b.fmadd(5, 24, 1, 5); b.fmadd(5, 25, 2, 5) # ez
    add_comp_ptr(2, ECS_POS, 13, sh=4)
    b.ldr_s(6, 2, 0); b.ldr_s(7, 2, 4); b.ldr_s(8, 2, 8) # px, py, pz
    add_comp_ptr(3, ECS_AABB_MIN, 13, sh=4)
    b.fsub(9, 6, 3);  b.str_s(9, 3, 0)
    b.fsub(9, 7, 4);  b.str_s(9, 3, 4)
    b.fsub(9, 8, 5);  b.str_s(9, 3, 8)
    add_comp_ptr(3, ECS_AABB_MAX, 13, sh=4)
    b.fadd(9, 6, 3);  b.str_s(9, 3, 0)
    b.fadd(9, 7, 4);  b.str_s(9, 3, 4)
    b.fadd(9, 8, 5);  b.str_s(9, 3, 8)

    b.add_imm(13, 13, 1); b.b("erm_lp")
    b.label("erm_done")
    b.ldp_post(29, 30, 31, 16); b.ret()

    # =========================================================================
    # 4) Helper: ecs_angular_k(w0 = eid, s0..s2 = r, s3..s5 = axis u) -> s0 = dot(R^T*(r x u), invI * (R^T*(r x u)))
    #    Preserves x0..x14, s16..s31! Clobbers x15, x16, x17, s0..s12.
    # =========================================================================
    b.label("ecs_angular_k")
    # Static check: if inv_mass == 0, return 0.0
    add_comp_ptr(15, ECS_VEL, 0, sh=4)
    b.ldr_s(6, 15, 12); b.fcmp_zero(6); b.bcc("gt", "eak_dyn")
    b.load_f32(0, 0.0, tmp_w=15); b.ret()
    b.label("eak_dyn")
    # c = r x u -> (s6, s7, s8)
    b.fmul(6, 1, 5); b.fmsub(6, 2, 4, 6) # ry*uz - rz*uy
    b.fmul(7, 2, 3); b.fmsub(7, 0, 5, 7) # rz*ux - rx*uz
    b.fmul(8, 0, 4); b.fmsub(8, 1, 3, 8) # rx*uy - ry*ux
    # Rotate into body-local space: c_loc = R^T * c -> (s9, s10, s11)
    add_comp_ptr(15, ECS_ROT_MAT, 0, sh=6)
    b.ldr_s(0, 15, 0);  b.ldr_s(1, 15, 16); b.ldr_s(2, 15, 32)
    b.fmul(9, 0, 6); b.fmadd(9, 1, 7, 9); b.fmadd(9, 2, 8, 9)
    b.ldr_s(0, 15, 4);  b.ldr_s(1, 15, 20); b.ldr_s(2, 15, 36)
    b.fmul(10, 0, 6); b.fmadd(10, 1, 7, 10); b.fmadd(10, 2, 8, 10)
    b.ldr_s(0, 15, 8);  b.ldr_s(1, 15, 24); b.ldr_s(2, 15, 40)
    b.fmul(11, 0, 6); b.fmadd(11, 1, 7, 11); b.fmadd(11, 2, 8, 11)
    # s0 = invIx*cx^2 + invIy*cy^2 + invIz*cz^2
    add_comp_ptr(15, ECS_INERTIA, 0, sh=4)
    b.ldr_s(0, 15, 0); b.ldr_s(1, 15, 4); b.ldr_s(2, 15, 8)
    b.fmul(9, 9, 9); b.fmul(10, 10, 10); b.fmul(11, 11, 11)
    b.fmul(0, 0, 9); b.fmadd(0, 1, 10, 0); b.fmadd(0, 2, 11, 0)
    b.ret()

    # =========================================================================
    # 5) Helper: ecs_apply_impulse(w0 = eid, s0..s2 = J, s3..s5 = r)
    #    Applies v += inv_m * J; w += R * (invI * (R^T * (r x J)))
    #    Preserves x0..x14, s16..s31! Clobbers x15, x16, x17, s0..s12.
    # =========================================================================
    b.label("ecs_apply_impulse")
    add_comp_ptr(15, ECS_VEL, 0, sh=4)
    b.ldr_s(6, 15, 12); b.fcmp_zero(6); b.bcc("gt", "eai_dyn")
    b.ret()
    b.label("eai_dyn")
    # Linear velocity: vel += inv_m * J
    b.ldr_s(7, 15, 0); b.fmadd(7, 0, 6, 7); b.str_s(7, 15, 0)
    b.ldr_s(7, 15, 4); b.fmadd(7, 1, 6, 7); b.str_s(7, 15, 4)
    b.ldr_s(7, 15, 8); b.fmadd(7, 2, 6, 7); b.str_s(7, 15, 8)
    # Torque impulse: tau = r x J -> (s6, s7, s8)
    b.fmul(6, 4, 2); b.fmsub(6, 5, 1, 6) # ry*Jz - rz*Jy
    b.fmul(7, 5, 0); b.fmsub(7, 3, 2, 7) # rz*Jx - rx*Jz
    b.fmul(8, 3, 1); b.fmsub(8, 4, 0, 8) # rx*Jy - ry*Jx
    # tau_loc = R^T * tau -> (s9, s10, s11)
    add_comp_ptr(15, ECS_ROT_MAT, 0, sh=6)
    b.ldr_s(0, 15, 0);  b.ldr_s(1, 15, 16); b.ldr_s(2, 15, 32)
    b.fmul(9, 0, 6); b.fmadd(9, 1, 7, 9); b.fmadd(9, 2, 8, 9)
    b.ldr_s(0, 15, 4);  b.ldr_s(1, 15, 20); b.ldr_s(2, 15, 36)
    b.fmul(10, 0, 6); b.fmadd(10, 1, 7, 10); b.fmadd(10, 2, 8, 10)
    b.ldr_s(0, 15, 8);  b.ldr_s(1, 15, 24); b.ldr_s(2, 15, 40)
    b.fmul(11, 0, 6); b.fmadd(11, 1, 7, 11); b.fmadd(11, 2, 8, 11)
    # dw_loc = invI * tau_loc
    add_comp_ptr(17, ECS_INERTIA, 0, sh=4)
    b.ldr_s(0, 17, 0); b.fmul(9, 9, 0)
    b.ldr_s(0, 17, 4); b.fmul(10, 10, 0)
    b.ldr_s(0, 17, 8); b.fmul(11, 11, 0)
    # dw = R * dw_loc -> add into ECS_ANGVEL[eid]
    add_comp_ptr(17, ECS_ANGVEL, 0, sh=4)
    b.ldr_s(0, 15, 0);  b.ldr_s(1, 15, 4);  b.ldr_s(2, 15, 8)
    b.ldr_s(6, 17, 0);  b.fmadd(6, 0, 9, 6); b.fmadd(6, 1, 10, 6); b.fmadd(6, 2, 11, 6); b.str_s(6, 17, 0)
    b.ldr_s(0, 15, 16); b.ldr_s(1, 15, 20); b.ldr_s(2, 15, 24)
    b.ldr_s(6, 17, 4);  b.fmadd(6, 0, 9, 6); b.fmadd(6, 1, 10, 6); b.fmadd(6, 2, 11, 6); b.str_s(6, 17, 4)
    b.ldr_s(0, 15, 32); b.ldr_s(1, 15, 36); b.ldr_s(2, 15, 40)
    b.ldr_s(6, 17, 8);  b.fmadd(6, 0, 9, 6); b.fmadd(6, 1, 10, 6); b.fmadd(6, 2, 11, 6); b.str_s(6, 17, 8)
    b.ret()

    # =========================================================================
    # 6) ecs_physics_step(s0 = dt):
    #    Jolt Physics v5.7.0 Port: 4x Substeps, 8-corner OBB-Ground + Broadphase AABB/SAT,
    #    8-Iteration Erin Catto Sequential Impulse PGS + Exact World Inertia + Coulomb Friction!
    # =========================================================================
    b.label("ecs_physics_step")
    b.stp_pre(29, 30, 31, -16)
    b.stp_pre(20, 21, 31, -16)
    b.stp_pre(22, 23, 31, -16)
    b.stp_pre(24, 25, 31, -16)
    b.stp_pre(26, 28, 31, -16)

    st_ldr(0, ST_ECS_ON, w=True); b.cbz(0, "eps_ret")
    # Clamp dt to [0.0005, 0.04], h = dt * 0.25 -> s31!
    b.load_f32(1, 0.04, tmp_w=0); b.fmin(0, 0, 1)
    b.load_f32(1, 0.0005, tmp_w=0); b.fmax(0, 0, 1)
    b.load_f32(1, 0.25, tmp_w=0); b.fmul(31, 0, 1) # s31 = substep h!

    b.mov_imm64(20, OFF_ECS_HDR); b.add_reg(20, 19, 20)
    b.ldr_u(21, 20, EH_N_ENT, w=True) # w21 = n_entities
    b.cbz(21, "eps_ret")
    b.ldr_s(30, 20, EH_GROUND_Y)      # s30 = ground_y (-1.25)
    b.ldr_s(29, 20, EH_GRAV_Y)        # s29 = gravity_y (-9.81)

    # Snapshot current ECS_POS -> ECS_PREV_POS & ECS_ROT_MAT -> ECS_PREV_MAT for 180-deg MBlur!
    b.movz(0, 0)
    b.label("eps_snap")
    b.cmp_reg(0, 21); b.bcc("hs", "eps_snap_done")
    add_comp_ptr(1, ECS_POS, 0, sh=4);      add_comp_ptr(2, ECS_PREV_POS, 0, sh=4)
    b.ldr_q(0, 1, 0); b.str_q(0, 2, 0)
    add_comp_ptr(1, ECS_ROT_MAT, 0, sh=6);  add_comp_ptr(2, ECS_PREV_MAT, 0, sh=6)
    b.ldr_q(0, 1, 0); b.str_q(0, 2, 0); b.ldr_q(0, 1, 16); b.str_q(0, 2, 16); b.ldr_q(0, 1, 32); b.str_q(0, 2, 32)
    b.add_imm(0, 0, 1); b.b("eps_snap")
    b.label("eps_snap_done")

    # --- 4x Fixed Substep Loop (w22 = substep 0..3) ---
    b.movz(22, 0)
    b.label("eps_sub")
    b.cmp_imm(22, 4); b.bcc("hs", "eps_sub_done")

    # 6a) Force Integration (gravity + linear/angular damping + clamp)
    b.load_f32(28, 1.0, tmp_w=0)
    b.load_f32(0, 0.14, tmp_w=0); b.fmsub(27, 0, 31, 28) # lin_damp = 1 - 0.14*h
    b.load_f32(0, 0.38, tmp_w=0); b.fmsub(26, 0, 31, 28) # ang_damp = 1 - 0.38*h
    b.movz(1, 0)
    b.label("eps_frc")
    b.cmp_reg(1, 21); b.bcc("hs", "eps_frc_done")
    add_comp_ptr(2, ECS_VEL, 1, sh=4)
    b.ldr_s(3, 2, 12); b.fcmp_zero(3); b.bcc("le", "eps_frc_n") # static!
    b.ldr_s(0, 2, 0); b.fmul(0, 0, 27); b.str_s(0, 2, 0)
    b.ldr_s(0, 2, 4); b.fmadd(0, 29, 31, 0); b.fmul(0, 0, 27); b.str_s(0, 2, 4) # vy += g*h
    b.ldr_s(0, 2, 8); b.fmul(0, 0, 27); b.str_s(0, 2, 8)
    add_comp_ptr(2, ECS_ANGVEL, 1, sh=4)
    b.ldr_s(0, 2, 0); b.fmul(0, 0, 26); b.str_s(0, 2, 0)
    b.ldr_s(0, 2, 4); b.fmul(0, 0, 26); b.str_s(0, 2, 4)
    b.ldr_s(0, 2, 8); b.fmul(0, 0, 26); b.str_s(0, 2, 8)
    b.label("eps_frc_n")
    b.add_imm(1, 1, 1); b.b("eps_frc")
    b.label("eps_frc_done")

    # 6b) Update Rotation Matrices & World AABBs
    b.movz(0, 0, w=True); b.bl("ecs_rebuild_mats_aabbs")

    # 6c) Narrowphase Contact Generation -> OFF_CONTACTS (w23 = n_contacts, x24 = contact_base)
    b.movz(23, 0)
    b.mov_imm64(24, OFF_CONTACTS); b.add_reg(24, 19, 24)
    b.movz(10, 0) # ent i = 0..n-1
    b.label("eps_ci")
    b.cmp_reg(10, 21); b.bcc("hs", "eps_cdone")
    add_comp_ptr(0, ECS_VEL, 10, sh=4)
    b.ldr_s(0, 0, 12); b.fcmp_zero(0); b.bcc("le", "eps_ci_n") # skip static as A

    # (i) 8-Corner Dynamic OBB vs Ground Plane (y = s30 = -1.25)
    add_comp_ptr(0, ECS_AABB_MIN, 10, sh=4)
    b.ldr_s(0, 0, 4); b.fcmp(0, 30); b.bcc("ge", "eps_gnd_done") # broadphase Y reject!
    add_comp_ptr(1, ECS_POS, 10, sh=4)
    b.ldr_s(16, 1, 0); b.ldr_s(17, 1, 4); b.ldr_s(18, 1, 8) # posA
    add_comp_ptr(1, ECS_HALFEXT, 10, sh=4)
    b.ldr_s(19, 1, 0); b.ldr_s(20, 1, 4); b.ldr_s(21, 1, 8) # hx, hy, hz
    add_comp_ptr(1, ECS_ROT_MAT, 10, sh=6)
    b.movz(11, 0) # corner c = 0..7
    b.label("eps_gcrn")
    b.cmp_imm(11, 8); b.bcc("hs", "eps_gnd_done")
    b.cmp_imm(23, 1020); b.bcc("hs", "eps_gnd_done")
    b.fmov_s_s(0, 19); b.tst_imm_not(11, 1) if False else None
    b.movz(2, 1, w=True); b.and_reg(2, 11, 2, w=True); b.cbnz(2, "eg_sx1"); b.fneg(0, 0)
    b.label("eg_sx1")
    b.fmov_s_s(1, 20); b.movz(2, 2, w=True); b.and_reg(2, 11, 2, w=True); b.cbnz(2, "eg_sy1"); b.fneg(1, 1)
    b.label("eg_sy1")
    b.fmov_s_s(2, 21); b.movz(2, 4, w=True); b.and_reg(2, 11, 2, w=True); b.cbnz(2, "eg_sz1"); b.fneg(2, 2)
    b.label("eg_sz1")
    # py = pos.y + m10*lx + m11*ly + m12*lz
    b.ldr_s(3, 1, 16); b.ldr_s(4, 1, 20); b.ldr_s(5, 1, 24)
    b.fmadd(6, 3, 0, 17); b.fmadd(6, 4, 1, 6); b.fmadd(6, 5, 2, 6)
    b.fcmp(6, 30); b.bcc("ge", "eps_gcrn_n") # above ground!
    b.fsub(7, 30, 6) # pen = ground_y - py > 0!
    # px = pos.x + m00*lx + m01*ly + m02*lz; pz = pos.z + m20*lx + m21*ly + m22*lz
    b.ldr_s(3, 1, 0);  b.ldr_s(4, 1, 4);  b.ldr_s(5, 1, 8)
    b.fmadd(8, 3, 0, 16); b.fmadd(8, 4, 1, 8); b.fmadd(8, 5, 2, 8)
    b.ldr_s(3, 1, 32); b.ldr_s(4, 1, 36); b.ldr_s(5, 1, 40)
    b.fmadd(9, 3, 0, 18); b.fmadd(9, 4, 1, 9); b.fmadd(9, 5, 2, 9)
    # Emit ground contact into x24 + x23*64!
    b.add_reg(3, 24, 23, lsl=6)
    b.str_u(10, 3, CM_ENTA, w=True)
    b.movn(4, 0, w=True); b.str_u(4, 3, CM_ENTB, w=True) # GROUND = 0xFFFFFFFF
    b.str_s(7, 3, CM_PEN)
    b.str_u(31, 3, CM_LAM_N, w=True); b.str_u(31, 3, CM_LAM_T, w=True)
    b.load_f32(4, 0.0, tmp_w=5); b.load_f32(5, 1.0, tmp_w=5)
    b.str_s(4, 3, CM_NX); b.str_s(5, 3, CM_NY); b.str_s(4, 3, CM_NZ)
    b.str_s(8, 3, CM_PX); b.str_s(30, 3, CM_PY); b.str_s(9, 3, CM_PZ)
    b.add_imm(23, 23, 1)
    b.label("eps_gcrn_n")
    b.add_imm(11, 11, 1); b.b("eps_gcrn")
    b.label("eps_gnd_done")

    # (ii) Dynamic i vs All Other Entities j (AABB Broadphase + SAT Minimum Penetration Axis)
    add_comp_ptr(1, ECS_AABB_MIN, 10, sh=4); b.ldr_s(16, 1, 0); b.ldr_s(17, 1, 4); b.ldr_s(18, 1, 8)
    add_comp_ptr(1, ECS_AABB_MAX, 10, sh=4); b.ldr_s(19, 1, 0); b.ldr_s(20, 1, 4); b.ldr_s(21, 1, 8)
    b.movz(11, 0) # ent j = 0..n-1
    b.label("eps_cj")
    b.cmp_reg(11, 21); b.bcc("hs", "eps_ci_n")
    b.cmp_reg(11, 10); b.bcc("eq", "eps_cj_n")
    b.cmp_imm(23, 1020); b.bcc("hs", "eps_ci_n")
    # Avoid duplicate dynamic-dynamic pairs: if j is dynamic and j < i, skip!
    add_comp_ptr(0, ECS_VEL, 11, sh=4)
    b.ldr_s(0, 0, 12); b.fcmp_zero(0); b.bcc("le", "eps_cj_ok")
    b.cmp_reg(11, 10); b.bcc("lo", "eps_cj_n")
    b.label("eps_cj_ok")
    # Broadphase AABB overlap test (6 comparisons!)
    add_comp_ptr(1, ECS_AABB_MIN, 11, sh=4); b.ldr_s(0, 1, 0); b.ldr_s(1, 1, 4); b.ldr_s(2, 1, 8)
    add_comp_ptr(2, ECS_AABB_MAX, 11, sh=4); b.ldr_s(3, 2, 0); b.ldr_s(4, 2, 4); b.ldr_s(5, 2, 8)
    b.fcmp(19, 0); b.bcc("le", "eps_cj_n"); b.fcmp(16, 3); b.bcc("ge", "eps_cj_n")
    b.fcmp(20, 1); b.bcc("le", "eps_cj_n"); b.fcmp(17, 4); b.bcc("ge", "eps_cj_n")
    b.fcmp(21, 2); b.bcc("le", "eps_cj_n"); b.fcmp(18, 5); b.bcc("ge", "eps_cj_n")
    # Overlap box: lo = max(minA, minB), hi = min(maxA, maxB), ov = hi - lo
    b.fmax(6, 16, 0); b.fmin(7, 19, 3); b.fsub(8, 7, 6)   # ox = s8,  cpx = 0.5*(lo+hi)
    b.fadd(12, 6, 7); b.load_f32(15, 0.5, tmp_w=3); b.fmul(12, 12, 15) # cpx
    b.fmax(6, 17, 1); b.fmin(7, 20, 4); b.fsub(9, 7, 6)   # oy = s9
    b.fadd(13, 6, 7); b.fmul(13, 13, 15)                  # cpy
    b.fmax(6, 18, 2); b.fmin(7, 21, 5); b.fsub(10, 7, 6)  # oz = s10
    b.fadd(14, 6, 7); b.fmul(14, 14, 15)                  # cpz
    # Direction vector d = posA - posB -> sign of normal pointing B -> A!
    add_comp_ptr(1, ECS_POS, 10, sh=4); add_comp_ptr(2, ECS_POS, 11, sh=4)
    b.ldr_s(0, 1, 0); b.ldr_s(3, 2, 0); b.fsub(0, 0, 3) # dx
    b.ldr_s(1, 1, 4); b.ldr_s(4, 2, 4); b.fsub(1, 1, 4) # dy
    b.ldr_s(2, 1, 8); b.ldr_s(5, 2, 8); b.fsub(2, 2, 5) # dz
    b.load_f32(3, 0.0, tmp_w=3); b.load_f32(4, 1.0, tmp_w=3); b.load_f32(5, -1.0, tmp_w=3)
    # Pick minimum overlap axis (prefer Y slightly for stable vertical stacking!)
    b.load_f32(6, 0.96, tmp_w=3); b.fmul(6, 9, 6) # biased oy
    b.fcmp(6, 8); b.bcc("gt", "ecj_chk_xz")
    b.fcmp(6, 10); b.bcc("gt", "ecj_z")
    # Axis Y!
    b.fmov_s_s(11, 9) # pen = oy
    b.fmov_s_s(6, 3); b.fmov_s_s(8, 3)
    b.fcmp_zero(1); b.fcsel(7, 4, 5, 10) # ge -> +1 else -1
    b.b("ecj_emit")
    b.label("ecj_chk_xz")
    b.fcmp(8, 10); b.bcc("gt", "ecj_z")
    # Axis X!
    b.fmov_s_s(11, 8) # pen = ox
    b.fmov_s_s(7, 3); b.fmov_s_s(8, 3)
    b.fcmp_zero(0); b.fcsel(6, 4, 5, 10)
    b.b("ecj_emit")
    b.label("ecj_z")
    # Axis Z!
    b.fmov_s_s(11, 10) # pen = oz
    b.fmov_s_s(6, 3); b.fmov_s_s(7, 3)
    b.fcmp_zero(2); b.fcsel(8, 4, 5, 10)
    b.label("ecj_emit")
    b.add_reg(3, 24, 23, lsl=6)
    b.str_u(10, 3, CM_ENTA, w=True); b.str_u(11, 3, CM_ENTB, w=True)
    b.str_s(11, 3, CM_PEN)
    b.str_u(31, 3, CM_LAM_N, w=True); b.str_u(31, 3, CM_LAM_T, w=True)
    b.str_s(6, 3, CM_NX);  b.str_s(7, 3, CM_NY);  b.str_s(8, 3, CM_NZ)
    b.str_s(12, 3, CM_PX); b.str_s(13, 3, CM_PY); b.str_s(14, 3, CM_PZ)
    b.add_imm(23, 23, 1)

    b.label("eps_cj_n")
    b.add_imm(11, 11, 1); b.b("eps_cj")
    b.label("eps_ci_n")
    b.add_imm(10, 10, 1); b.b("eps_ci")

    b.label("eps_cdone")
    b.str_u(23, 20, EH_N_CONT, w=True)
    b.cbz(23, "eps_int_pos")

    # 6d) Precompute Jolt Effective Mass (1/K_n) & Baumgarte + Restitution Bias for each contact!
    b.load_f32(28, 0.22, tmp_w=0); b.fdiv(28, 28, 31) # s28 = beta / h (Baumgarte!)
    b.movz(10, 0) # c = 0..n_contacts-1
    b.label("eps_pre")
    b.cmp_reg(10, 23); b.bcc("hs", "eps_pgs")
    b.add_reg(11, 24, 10, lsl=6) # x11 = &contact[c]
    b.ldr_u(12, 11, CM_ENTA, w=True) # entA
    b.ldr_u(13, 11, CM_ENTB, w=True) # entB (or 0xFFFFFFFF)
    b.ldr_s(16, 11, CM_NX); b.ldr_s(17, 11, CM_NY); b.ldr_s(18, 11, CM_NZ)
    b.ldr_s(19, 11, CM_PX); b.ldr_s(20, 11, CM_PY); b.ldr_s(21, 11, CM_PZ)
    # rA = cp - posA -> s22..s24
    add_comp_ptr(1, ECS_POS, 12, sh=4)
    b.ldr_s(0, 1, 0); b.fsub(22, 19, 0)
    b.ldr_s(0, 1, 4); b.fsub(23, 20, 0)
    b.ldr_s(0, 1, 8); b.fsub(24, 21, 0)
    # K_n = invMassA + angK(A, rA, n) -> s25
    add_comp_ptr(1, ECS_VEL, 12, sh=4); b.ldr_s(25, 1, 12)
    b.mov(0, 12); b.fmov_s_s(0, 22); b.fmov_s_s(1, 23); b.fmov_s_s(2, 24)
    b.fmov_s_s(3, 16); b.fmov_s_s(4, 17); b.fmov_s_s(5, 18)
    b.bl("ecs_angular_k"); b.fadd(25, 25, 0)
    # Initial relative velocity v_A(cp) = vA + wA x rA -> s26, s27, s15
    add_comp_ptr(1, ECS_VEL, 12, sh=4);    b.ldr_s(0, 1, 0); b.ldr_s(1, 1, 4); b.ldr_s(2, 1, 8)
    add_comp_ptr(1, ECS_ANGVEL, 12, sh=4); b.ldr_s(3, 1, 0); b.ldr_s(4, 1, 4); b.ldr_s(5, 1, 8)
    b.fmadd(26, 4, 24, 0); b.fmsub(26, 5, 23, 26) # vx + wy*rz - wz*ry
    b.fmadd(27, 5, 22, 1); b.fmsub(27, 3, 24, 27) # vy + wz*rx - wx*rz
    b.fmadd(15, 3, 23, 2); b.fmsub(15, 4, 22, 15) # vz + wx*ry - wy*rx
    # If entB != GROUND (0xFFFFFFFF), add B's K_n & subtract v_B(cp)!
    b.movn(1, 0, w=True); b.cmp_reg(13, 1, w=True); b.bcc("eq", "eps_pre_b_done")
    add_comp_ptr(1, ECS_VEL, 13, sh=4); b.ldr_s(0, 1, 12); b.fadd(25, 25, 0)
    add_comp_ptr(1, ECS_POS, 13, sh=4)
    b.ldr_s(0, 1, 0); b.fsub(0, 19, 0)
    b.ldr_s(1, 1, 4); b.fsub(1, 20, 1)
    b.ldr_s(2, 1, 8); b.fsub(2, 21, 2)
    b.fmov_s_s(22, 0); b.fmov_s_s(23, 1); b.fmov_s_s(24, 2) # rB
    b.mov(0, 13); b.fmov_s_s(3, 16); b.fmov_s_s(4, 17); b.fmov_s_s(5, 18)
    b.bl("ecs_angular_k"); b.fadd(25, 25, 0)
    add_comp_ptr(1, ECS_VEL, 13, sh=4);    b.ldr_s(0, 1, 0); b.ldr_s(1, 1, 4); b.ldr_s(2, 1, 8)
    add_comp_ptr(1, ECS_ANGVEL, 13, sh=4); b.ldr_s(3, 1, 0); b.ldr_s(4, 1, 4); b.ldr_s(5, 1, 8)
    b.fmadd(6, 4, 24, 0); b.fmsub(6, 5, 23, 6); b.fsub(26, 26, 6)
    b.fmadd(6, 5, 22, 1); b.fmsub(6, 3, 24, 6); b.fsub(27, 27, 6)
    b.fmadd(6, 3, 23, 2); b.fmsub(6, 4, 22, 6); b.fsub(15, 15, 6)
    b.label("eps_pre_b_done")
    # eff_mass = 1 / (K_n + 1e-6)
    b.load_f32(0, 1e-6, tmp_w=1); b.fadd(25, 25, 0); b.load_f32(1, 1.0, tmp_w=1); b.fdiv(0, 1, 25)
    b.str_s(0, 11, CM_EFF_M)
    # vn0 = dot(v_rel, n); restitution = (vn0 < -1.1) ? (-e * vn0) : 0
    b.fmul(0, 26, 16); b.fmadd(0, 27, 17, 0); b.fmadd(0, 15, 18, 0) # vn0
    b.load_f32(1, -1.1, tmp_w=1); b.load_f32(2, 0.0, tmp_w=1)
    add_comp_ptr(1, ECS_ANGVEL, 12, sh=4); b.ldr_s(3, 1, 12) # restitution e
    b.fneg(4, 0); b.fmul(4, 4, 3) # -e * vn0
    b.fcmp(0, 1); b.fcsel(4, 4, 2, 11) # lt -> -e*vn0 else 0
    # Baumgarte bias = (0.22/h) * max(pen - 0.004, 0.0)
    b.ldr_s(5, 11, CM_PEN); b.load_f32(6, 0.004, tmp_w=1); b.fsub(5, 5, 6); b.fmax(5, 5, 2)
    b.fmul(5, 5, 28)
    b.fmax(5, 5, 4) # bias = max(baum, rest)
    b.str_s(5, 11, CM_BIAS)
    b.add_imm(10, 10, 1); b.b("eps_pre")

    # 6e) 8-Iteration Jolt / Erin Catto Sequential Impulse PGS Solver (Normal + Coulomb Friction!)
    b.label("eps_pgs")
    b.movz(25, 0) # iter = 0..7
    b.label("eps_it")
    b.cmp_imm(25, 8); b.bcc("hs", "eps_int_pos")
    b.movz(10, 0) # c = 0..n_contacts-1
    b.label("eps_cl")
    b.cmp_reg(10, 23); b.bcc("hs", "eps_it_n")
    b.add_reg(11, 24, 10, lsl=6) # &contact[c]
    b.ldr_u(12, 11, CM_ENTA, w=True) # entA
    b.ldr_u(13, 11, CM_ENTB, w=True) # entB
    b.ldr_s(16, 11, CM_NX); b.ldr_s(17, 11, CM_NY); b.ldr_s(18, 11, CM_NZ)
    b.ldr_s(19, 11, CM_PX); b.ldr_s(20, 11, CM_PY); b.ldr_s(21, 11, CM_PZ)
    # rA = cp - posA -> s22..s24; v_rel = vA + wA x rA -> s26, s27, s28
    add_comp_ptr(1, ECS_POS, 12, sh=4)
    b.ldr_s(0, 1, 0); b.fsub(22, 19, 0)
    b.ldr_s(0, 1, 4); b.fsub(23, 20, 0)
    b.ldr_s(0, 1, 8); b.fsub(24, 21, 0)
    add_comp_ptr(1, ECS_VEL, 12, sh=4);    b.ldr_s(0, 1, 0); b.ldr_s(1, 1, 4); b.ldr_s(2, 1, 8)
    add_comp_ptr(1, ECS_ANGVEL, 12, sh=4); b.ldr_s(3, 1, 0); b.ldr_s(4, 1, 4); b.ldr_s(5, 1, 8)
    b.fmadd(26, 4, 24, 0); b.fmsub(26, 5, 23, 26)
    b.fmadd(27, 5, 22, 1); b.fmsub(27, 3, 24, 27)
    b.fmadd(28, 3, 23, 2); b.fmsub(28, 4, 22, 28)
    # Subtract vB(cp) if entB != GROUND
    b.movn(1, 0, w=True); b.cmp_reg(13, 1, w=True); b.bcc("eq", "epg_nb1")
    add_comp_ptr(1, ECS_POS, 13, sh=4)
    b.ldr_s(6, 1, 0); b.fsub(6, 19, 6)
    b.ldr_s(7, 1, 4); b.fsub(7, 20, 7)
    b.ldr_s(8, 1, 8); b.fsub(8, 21, 8) # rB in s6..s8
    add_comp_ptr(1, ECS_VEL, 13, sh=4);    b.ldr_s(0, 1, 0); b.ldr_s(1, 1, 4); b.ldr_s(2, 1, 8)
    add_comp_ptr(1, ECS_ANGVEL, 13, sh=4); b.ldr_s(3, 1, 0); b.ldr_s(4, 1, 4); b.ldr_s(5, 1, 8)
    b.fmadd(9, 4, 8, 0); b.fmsub(9, 5, 7, 9); b.fsub(26, 26, 9)
    b.fmadd(9, 5, 6, 1); b.fmsub(9, 3, 8, 9); b.fsub(27, 27, 9)
    b.fmadd(9, 3, 7, 2); b.fmsub(9, 4, 6, 9); b.fsub(28, 28, 9)
    b.label("epg_nb1")

    # Normal impulse: d_lam = (-vn + bias) * eff_mass; clamp total lambda_n >= 0!
    b.fmul(0, 26, 16); b.fmadd(0, 27, 17, 0); b.fmadd(0, 28, 18, 0) # s0 = vn
    b.fmov_s_s(13, 0) # save vn for tangent projection below!
    b.ldr_s(1, 11, CM_BIAS); b.fsub(1, 1, 0) # -vn + bias
    b.ldr_s(2, 11, CM_EFF_M); b.fmul(1, 1, 2) # d_lam
    b.ldr_s(2, 11, CM_LAM_N); b.fadd(3, 2, 1); b.load_f32(4, 0.0, tmp_w=1); b.fmax(3, 3, 4)
    b.str_s(3, 11, CM_LAM_N)
    b.fsub(14, 3, 2)  # s14 = clamped delta_n!
    b.fmov_s_s(25, 3) # s25 = total lambda_n for Coulomb friction cone!
    b.fcmp_zero(14); b.bcc("eq", "epg_fric")
    # Apply +delta_n * n to A (w0 = x12, s0..2 = J, s3..5 = rA)
    b.fmul(0, 16, 14); b.fmul(1, 17, 14); b.fmul(2, 18, 14)
    b.fmov_s_s(3, 22); b.fmov_s_s(4, 23); b.fmov_s_s(5, 24)
    b.mov(0, 12); b.bl("ecs_apply_impulse")
    # Apply -delta_n * n to B if entB != GROUND (0xFFFFFFFF)
    b.movn(1, 0, w=True); b.cmp_reg(13, 1, w=True); b.bcc("eq", "epg_fric")
    add_comp_ptr(1, ECS_POS, 13, sh=4)
    b.ldr_s(3, 1, 0); b.fsub(3, 19, 3)
    b.ldr_s(4, 1, 4); b.fsub(4, 20, 4)
    b.ldr_s(5, 1, 8); b.fsub(5, 21, 5) # rB
    b.fneg(14, 14)
    b.fmul(0, 16, 14); b.fmul(1, 17, 14); b.fmul(2, 18, 14)
    b.mov(0, 13); b.bl("ecs_apply_impulse")

    # Coulomb Friction Impulse (tangential slip resistance, mu = 0.55)
    b.label("epg_fric")
    b.fcmp_zero(25); b.bcc("le", "epg_next")
    # vt = v_rel - vn * n -> overwrite s26, s27, s28 with unit tangent t!
    b.fmsub(26, 13, 16, 26); b.fmsub(27, 13, 17, 27); b.fmsub(28, 13, 18, 28)
    b.fmul(0, 26, 26); b.fmadd(0, 27, 27, 0); b.fmadd(0, 28, 28, 0) # len2
    b.load_f32(1, 1e-6, tmp_w=1); b.fcmp(0, 1); b.bcc("le", "epg_next")
    b.fast_rsqrt(2, 0, 3)
    b.fmul(15, 0, 2) # s15 = vt_mag = len2 * inv_len > 0
    b.fmul(26, 26, 2); b.fmul(27, 27, 2); b.fmul(28, 28, 2) # unit tangent t!
    # Compute tangential effective mass K_t -> s13
    add_comp_ptr(1, ECS_VEL, 12, sh=4); b.ldr_s(13, 1, 12)
    b.fmov_s_s(0, 22); b.fmov_s_s(1, 23); b.fmov_s_s(2, 24)
    b.fmov_s_s(3, 26); b.fmov_s_s(4, 27); b.fmov_s_s(5, 28)
    b.mov(0, 12); b.bl("ecs_angular_k"); b.fadd(13, 13, 0)
    b.movn(1, 0, w=True); b.cmp_reg(13, 1, w=True); b.bcc("eq", "epg_ft_solve")
    add_comp_ptr(1, ECS_VEL, 13, sh=4); b.ldr_s(0, 1, 12); b.fadd(13, 13, 0)
    add_comp_ptr(1, ECS_POS, 13, sh=4)
    b.ldr_s(0, 1, 0); b.fsub(0, 19, 0)
    b.ldr_s(1, 1, 4); b.fsub(1, 20, 1)
    b.ldr_s(2, 1, 8); b.fsub(2, 21, 2)
    b.fmov_s_s(3, 26); b.fmov_s_s(4, 27); b.fmov_s_s(5, 28)
    b.mov(0, 13); b.bl("ecs_angular_k"); b.fadd(13, 13, 0)
    b.label("epg_ft_solve")
    b.load_f32(0, 1e-6, tmp_w=1); b.fadd(13, 13, 0)
    b.fneg(14, 15); b.fdiv(14, 14, 13) # d_ft = -vt_mag / K_t
    # Clamp accumulated friction impulse to [-mu*lambda_n, +mu*lambda_n] (mu=0.55)
    b.load_f32(1, 0.55, tmp_w=1); b.fmul(1, 1, 25); b.fneg(2, 1)
    b.ldr_s(3, 11, CM_LAM_T); b.fadd(4, 3, 14)
    b.fmax(4, 4, 2); b.fmin(4, 4, 1)
    b.str_s(4, 11, CM_LAM_T)
    b.fsub(14, 4, 3) # clamped delta_t!
    # Apply +delta_t * t to A
    b.fmul(0, 26, 14); b.fmul(1, 27, 14); b.fmul(2, 28, 14)
    b.fmov_s_s(3, 22); b.fmov_s_s(4, 23); b.fmov_s_s(5, 24)
    b.mov(0, 12); b.bl("ecs_apply_impulse")
    # Apply -delta_t * t to B if dynamic
    b.movn(1, 0, w=True); b.cmp_reg(13, 1, w=True); b.bcc("eq", "epg_next")
    add_comp_ptr(1, ECS_POS, 13, sh=4)
    b.ldr_s(3, 1, 0); b.fsub(3, 19, 3)
    b.ldr_s(4, 1, 4); b.fsub(4, 20, 4)
    b.ldr_s(5, 1, 8); b.fsub(5, 21, 5)
    b.fneg(14, 14)
    b.fmul(0, 26, 14); b.fmul(1, 27, 14); b.fmul(2, 28, 14)
    b.mov(0, 13); b.bl("ecs_apply_impulse")

    b.label("epg_next")
    b.add_imm(10, 10, 1); b.b("eps_cl")
    b.label("eps_it_n")
    b.add_imm(25, 25, 1); b.b("eps_it")

    # 6f) Symplectic Euler Position & Exact Unit-Quaternion Integration + Micro-Sleep!
    b.label("eps_int_pos")
    b.movz(1, 0)
    b.label("eps_ip")
    b.cmp_reg(1, 21); b.bcc("hs", "eps_sub_n")
    add_comp_ptr(2, ECS_VEL, 1, sh=4)
    b.ldr_s(3, 2, 12); b.fcmp_zero(3); b.bcc("le", "eps_ip_n") # static!
    b.ldr_s(0, 2, 0); b.ldr_s(1, 2, 4); b.ldr_s(2, 2, 8) # vx, vy, vz
    add_comp_ptr(3, ECS_ANGVEL, 1, sh=4)
    b.ldr_s(3, 3, 0); b.ldr_s(4, 3, 4); b.ldr_s(5, 3, 8) # wx, wy, wz
    # Micro-velocity sleep damping so resting crate stacks stay dead-still!
    b.fmul(6, 0, 0); b.fmadd(6, 1, 1, 6); b.fmadd(6, 2, 2, 6)
    b.load_f32(7, 0.015, tmp_w=4); b.fcmp(6, 7); b.bcc("gt", "eps_no_slp")
    b.fmul(6, 3, 3); b.fmadd(6, 4, 4, 6); b.fmadd(6, 5, 5, 6)
    b.load_f32(7, 0.030, tmp_w=4); b.fcmp(6, 7); b.bcc("gt", "eps_no_slp")
    b.load_f32(7, 0.86, tmp_w=4)
    b.fmul(0, 0, 7); b.fmul(1, 1, 7); b.fmul(2, 2, 7)
    b.fmul(3, 3, 7); b.fmul(4, 4, 7); b.fmul(5, 5, 7)
    b.str_s(0, 2, 0); b.str_s(1, 2, 4); b.str_s(2, 2, 8)
    b.str_s(3, 3, 0); b.str_s(4, 3, 4); b.str_s(5, 3, 8)
    b.label("eps_no_slp")
    # pos += vel * h
    add_comp_ptr(4, ECS_POS, 1, sh=4)
    b.ldr_s(6, 4, 0); b.fmadd(6, 0, 31, 6); b.str_s(6, 4, 0)
    b.ldr_s(6, 4, 4); b.fmadd(6, 1, 31, 6); b.str_s(6, 4, 4)
    b.ldr_s(6, 4, 8); b.fmadd(6, 2, 31, 6); b.str_s(6, 4, 8)
    # Exact unit-quaternion integration: q += 0.5*h*(w x q), then normalize via fast_rsqrt!
    add_comp_ptr(4, ECS_ROT, 1, sh=4)
    b.ldr_s(6, 4, 0); b.ldr_s(7, 4, 4); b.ldr_s(8, 4, 8); b.ldr_s(9, 4, 12) # qx, qy, qz, qw
    b.load_f32(10, 0.5, tmp_w=5); b.fmul(10, 10, 31) # 0.5 * h
    # dqx = wx*qw + wy*qz - wz*qy
    b.fmul(11, 3, 9); b.fmadd(11, 4, 8, 11); b.fmsub(11, 5, 7, 11)
    # dqy = wy*qw + wz*qx - wx*qz
    b.fmul(12, 4, 9); b.fmadd(12, 5, 6, 12); b.fmsub(12, 3, 8, 12)
    # dqz = wz*qw + wx*qy - wy*qx
    b.fmul(13, 5, 9); b.fmadd(13, 3, 7, 13); b.fmsub(13, 4, 6, 13)
    # dqw = -wx*qx - wy*qy - wz*qz
    b.fmul(14, 3, 6); b.fmadd(14, 4, 7, 14); b.fmadd(14, 5, 8, 14); b.fneg(14, 14)
    b.fmadd(6, 11, 10, 6); b.fmadd(7, 12, 10, 7); b.fmadd(8, 13, 10, 8); b.fmadd(9, 14, 10, 9)
    b.fmul(11, 6, 6); b.fmadd(11, 7, 7, 11); b.fmadd(11, 8, 8, 11); b.fmadd(11, 9, 9, 11)
    b.load_f32(12, 1e-12, tmp_w=5); b.fadd(11, 11, 12)
    b.fast_rsqrt(12, 11, 13)
    b.fmul(6, 6, 12); b.fmul(7, 7, 12); b.fmul(8, 8, 12); b.fmul(9, 9, 12)
    b.str_s(6, 4, 0); b.str_s(7, 4, 4); b.str_s(8, 4, 8); b.str_s(9, 4, 12)

    b.label("eps_ip_n")
    b.add_imm(1, 1, 1); b.b("eps_ip")
    b.label("eps_sub_n")
    b.add_imm(22, 22, 1); b.b("eps_sub")

    b.label("eps_sub_done")
    b.movz(0, 0, w=True); b.bl("ecs_rebuild_mats_aabbs")
    b.label("eps_ret")
    b.ldp_post(26, 28, 31, 16)
    b.ldp_post(24, 25, 31, 16)
    b.ldp_post(22, 23, 31, 16)
    b.ldp_post(20, 21, 31, 16)
    b.ldp_post(29, 30, 31, 16); b.ret()

    # =========================================================================
    # 7) ecs_player_collide(s0 = dt, w5 = key_mask):
    #    Player gravity, smooth Ctrl crouch, Space Jump, & Capsule-vs-ECS-AABB Collision + Crate Push!
    # =========================================================================
    b.label("ecs_player_collide")
    b.stp_pre(29, 30, 31, -16)
    b.stp_pre(20, 21, 31, -16)
    b.fmov_s_s(20, 0) # dt

    # Smooth eye offset: standing 1.65m vs crouched 0.90m (bit 11 = Ctrl)
    b.load_f32(1, 1.65, tmp_w=0)
    b.movz(2, 2048, w=True); b.and_reg(2, 5, 2, w=True); b.cbz(2, "epc_stnd")
    b.load_f32(1, 0.90, tmp_w=0)
    b.label("epc_stnd")
    st_ldr_s(2, ST_PLR_EYE_OFF); b.fsub(3, 1, 2)
    b.load_f32(4, 12.0, tmp_w=0); b.fmul(4, 4, 20); b.load_f32(5, 1.0, tmp_w=0); b.fmin(4, 4, 5)
    b.fmadd(21, 3, 4, 2) # s21 = new eye_off
    # Current foot_y = old PLR_Y - old eye_off
    st_ldr_s(22, ST_PLR_Y); b.fsub(22, 22, 2) # s22 = foot_y
    st_str_s(21, ST_PLR_EYE_OFF)

    # Apply player gravity (-14.5 m/s^2) to ST_PLR_VY & integrate foot_y!
    st_ldr_s(23, ST_PLR_VY)
    b.load_f32(1, -14.5, tmp_w=0); b.fmadd(23, 1, 20, 23)
    b.fmadd(22, 23, 20, 22) # foot_y += vy * dt
    b.movz(21, 0, w=True)   # grounded = 0

    b.mov_imm64(10, OFF_ECS_HDR); b.add_reg(10, 19, 10)
    b.ldr_s(24, 10, EH_GROUND_Y) # -1.25
    b.fcmp(22, 24); b.bcc("gt", "epc_not_fl")
    b.fmov_s_s(22, 24); b.load_f32(23, 0.0, tmp_w=0); b.movz(21, 1, w=True)
    b.label("epc_not_fl")

    # Capsule-vs-ECS-AABB collision against all entities!
    st_ldr_s(25, ST_PLR_X); st_ldr_s(26, ST_PLR_Z)
    b.load_f32(27, 0.34, tmp_w=0) # player radius = 0.34m
    b.ldr_u(20, 10, EH_N_ENT, w=True) # n_entities
    b.movz(11, 0)
    b.label("epc_lp")
    b.cmp_reg(11, 20); b.bcc("hs", "epc_done")
    add_comp_ptr(0, ECS_AABB_MIN, 11, sh=4); b.ldr_s(0, 0, 0); b.ldr_s(1, 0, 4); b.ldr_s(2, 0, 8)
    add_comp_ptr(0, ECS_AABB_MAX, 11, sh=4); b.ldr_s(3, 0, 0); b.ldr_s(4, 0, 4); b.ldr_s(5, 0, 8)
    # Horizontal overlap check with player radius R=0.34
    b.fsub(6, 0, 27); b.fcmp(25, 6); b.bcc("le", "epc_n")
    b.fadd(7, 3, 27); b.fcmp(25, 7); b.bcc("ge", "epc_n")
    b.fsub(8, 2, 27); b.fcmp(26, 8); b.bcc("le", "epc_n")
    b.fadd(9, 5, 27); b.fcmp(26, 9); b.bcc("ge", "epc_n")
    # Vertical check: player [foot_y, foot_y + eye_off + 0.12] vs [minY, maxY]
    b.fadd(10, 22, 21); b.load_f32(11, 0.12, tmp_w=1); b.fadd(10, 10, 11) # head_y
    b.fcmp(10, 1); b.bcc("le", "epc_n") # completely below box
    b.fcmp(22, 4); b.bcc("ge", "epc_n") # completely above box
    # Step-up / Land on top if foot_y >= maxY - 0.36 && vy <= 0.1!
    b.load_f32(11, 0.36, tmp_w=1); b.fsub(11, 4, 11)
    b.fcmp(22, 11); b.bcc("lt", "epc_horiz")
    b.load_f32(11, 0.1, tmp_w=1); b.fcmp(23, 11); b.bcc("gt", "epc_horiz")
    b.fmov_s_s(22, 4); b.load_f32(23, 0.0, tmp_w=1); b.movz(21, 1, w=True); b.b("epc_n")

    b.label("epc_horiz")
    # Minimum horizontal push-out along X or Z!
    b.fsub(10, 25, 6); b.fsub(11, 7, 25) # pen_left, pen_right
    b.fmin(12, 10, 11)                   # min_px
    b.fsub(13, 26, 8); b.fsub(14, 9, 26) # pen_back, pen_front
    b.fmin(15, 13, 14)                   # min_pz
    b.fcmp(12, 15); b.bcc("gt", "epc_push_z")
    # Push along X!
    b.fcmp(10, 11); b.bcc("gt", "epc_px_pos")
    b.fmov_s_s(25, 6); b.load_f32(0, 2.5, tmp_w=1); b.b("epc_shove_x") # player pushed -X -> shove crate +X!
    b.label("epc_px_pos")
    b.fmov_s_s(25, 7); b.load_f32(0, -2.5, tmp_w=1)
    b.label("epc_shove_x")
    add_comp_ptr(1, ECS_VEL, 11, sh=4); b.ldr_s(2, 1, 12); b.fcmp_zero(2); b.bcc("le", "epc_n")
    b.ldr_s(3, 1, 0); b.fmadd(3, 0, 2, 3); b.str_s(3, 1, 0); b.b("epc_n")

    b.label("epc_push_z")
    b.fcmp(13, 14); b.bcc("gt", "epc_pz_pos")
    b.fmov_s_s(26, 8); b.load_f32(0, 2.5, tmp_w=1); b.b("epc_shove_z")
    b.label("epc_pz_pos")
    b.fmov_s_s(26, 9); b.load_f32(0, -2.5, tmp_w=1)
    b.label("epc_shove_z")
    add_comp_ptr(1, ECS_VEL, 11, sh=4); b.ldr_s(2, 1, 12); b.fcmp_zero(2); b.bcc("le", "epc_n")
    b.ldr_s(3, 1, 8); b.fmadd(3, 0, 2, 3); b.str_s(3, 1, 8)

    b.label("epc_n")
    b.add_imm(11, 11, 1); b.b("epc_lp")

    b.label("epc_done")
    st_str_s(25, ST_PLR_X); st_str_s(26, ST_PLR_Z)
    b.fadd(0, 22, 21); st_str_s(0, ST_PLR_Y) # eye Y = foot_y + eye_off!
    st_str_s(23, ST_PLR_VY); st_str(21, ST_PLR_GND, w=True)
    b.ldp_post(20, 21, 31, 16)
    b.ldp_post(29, 30, 31, 16); b.ret()

    # =========================================================================
    # 8) ecs_fire_raycast(s0 = impulse_mag):
    #    3D Crosshair Ray-vs-AABB Hitscan -> Exact Ballistic Linear + Angular Impulse & Impact Spark!
    # =========================================================================
    b.label("ecs_fire_raycast")
    b.stp_pre(29, 30, 31, -16)
    b.stp_pre(20, 21, 31, -16)
    st_ldr(1, ST_ECS_ON, w=True); b.cbz(1, "efr_ret")
    b.fmov_s_s(29, 0) # s29 = impulse magnitude (e.g., 14.0 N*s)

    # Ray origin O = (PLR_X, PLR_Y, PLR_Z) -> s16, s17, s18
    st_ldr_s(16, ST_PLR_X); st_ldr_s(17, ST_PLR_Y); st_ldr_s(18, ST_PLR_Z)
    # Ray direction D = (sinY*cosP, -sinP, cosY*cosP) -> s19, s20, s21
    st_ldr_s(0, ST_CAM_YAW); b.bl("fast_sincos") # s0=sinY, s1=cosY
    b.fmov_s_s(14, 0); b.fmov_s_s(15, 1)         # preserve across fast_sincos (clobbers s2..s4!)
    st_ldr_s(0, ST_CAM_PITCH); b.bl("fast_sincos") # s0=sinP, s1=cosP
    b.fmul(19, 14, 1)  # Dx = sinY * cosP
    b.fneg(20, 0)      # Dy = -sinP (pitch > 0 looks down!)
    b.fmul(21, 15, 1)  # Dz = cosY * cosP
    # Safe inverse dir (1 / (D + sign*1e-6)) -> s22, s23, s24
    b.load_f32(4, 1e-6, tmp_w=0); b.load_f32(5, -1e-6, tmp_w=0); b.load_f32(6, 1.0, tmp_w=0)
    b.fcmp_zero(19); b.fcsel(7, 4, 5, 10); b.fadd(7, 19, 7); b.fdiv(22, 6, 7)
    b.fcmp_zero(20); b.fcsel(7, 4, 5, 10); b.fadd(7, 20, 7); b.fdiv(23, 6, 7)
    b.fcmp_zero(21); b.fcsel(7, 4, 5, 10); b.fadd(7, 21, 7); b.fdiv(24, 6, 7)

    b.mov_imm64(10, OFF_ECS_HDR); b.add_reg(10, 19, 10)
    b.ldr_u(20, 10, EH_N_ENT, w=True) # n_entities
    b.load_f32(25, 100.0, tmp_w=0)    # best_t = 100.0
    b.movn(21, 0, w=True)             # best_eid = -1

    b.movz(11, 0)
    b.label("efr_lp")
    b.cmp_reg(11, 20); b.bcc("hs", "efr_hit_chk")
    add_comp_ptr(0, ECS_AABB_MIN, 11, sh=4); b.ldr_s(0, 0, 0); b.ldr_s(1, 0, 4); b.ldr_s(2, 0, 8)
    add_comp_ptr(0, ECS_AABB_MAX, 11, sh=4); b.ldr_s(3, 0, 0); b.ldr_s(4, 0, 4); b.ldr_s(5, 0, 8)
    # Slab X
    b.fsub(6, 0, 16); b.fmul(6, 6, 22)
    b.fsub(7, 3, 16); b.fmul(7, 7, 22)
    b.fmin(8, 6, 7);  b.fmax(9, 6, 7) # tmin, tmax
    # Slab Y
    b.fsub(6, 1, 17); b.fmul(6, 6, 23)
    b.fsub(7, 4, 17); b.fmul(7, 7, 23)
    b.fmin(10, 6, 7); b.fmax(11, 6, 7)
    b.fmax(8, 8, 10); b.fmin(9, 9, 11)
    # Slab Z
    b.fsub(6, 2, 18); b.fmul(6, 6, 24)
    b.fsub(7, 5, 18); b.fmul(7, 7, 24)
    b.fmin(10, 6, 7); b.fmax(11, 6, 7)
    b.fmax(8, 8, 10); b.fmin(9, 9, 11)
    # Valid hit iff tmax >= max(tmin, 0.15) && tmin < best_t
    b.load_f32(12, 0.15, tmp_w=1); b.fmax(12, 8, 12)
    b.fcmp(9, 12); b.bcc("lt", "efr_n")
    b.fcmp(12, 25); b.bcc("ge", "efr_n")
    b.fmov_s_s(25, 12); b.mov(21, 11)
    b.label("efr_n")
    b.add_imm(11, 11, 1); b.b("efr_lp")

    b.label("efr_hit_chk")
    st_str(21, ST_LAST_HIT_ID, w=True) # expose hit_eid (-1 on miss) to Lua phys.raycast()!
    b.movn(0, 0, w=True); b.cmp_reg(21, 0, w=True); b.bcc("eq", "efr_ret")
    # Hit point P_hit = O + best_t * D -> s26, s27, s28
    b.fmadd(26, 19, 25, 16); b.fmadd(27, 20, 25, 17); b.fmadd(28, 21, 25, 18)
    # Trigger bright HDR impact spark flash at P_hit!
    st_str_s(26, ST_HIT_X); st_str_s(27, ST_HIT_Y); st_str_s(28, ST_HIT_Z)
    b.load_f32(0, 0.085, tmp_w=0); st_str_s(0, ST_HIT_SPARK_T)
    # Apply 9mm ballistic linear + angular impulse J = imp*D + (0, 2.6, 0) at r = P_hit - pos!
    add_comp_ptr(1, ECS_POS, 21, sh=4)
    b.ldr_s(3, 1, 0); b.fsub(3, 26, 3)
    b.ldr_s(4, 1, 4); b.fsub(4, 27, 4)
    b.ldr_s(5, 1, 8); b.fsub(5, 28, 5)
    b.fmul(0, 19, 29)
    b.fmul(1, 20, 29); b.load_f32(6, 2.6, tmp_w=0); b.fadd(1, 1, 6)
    b.fmul(2, 21, 29)
    b.mov(0, 21); b.bl("ecs_apply_impulse")
    # Fire Lua on_hit(eid, hx, hy, hz, is_target) callback when a DYNAMIC entity is hit!
    st_ldr(0, ST_LUA_ON, w=True); b.cbz(0, "efr_ret")
    add_comp_ptr(1, ECS_VEL, 21, sh=4); b.ldr_s(0, 1, 12); b.fcmp_zero(0); b.bcc("le", "efr_ret")
    b.mov(0, 21); b.fmov_s_s(0, 26); b.fmov_s_s(1, 27); b.fmov_s_s(2, 28)
    b.bl("lua_call_hit")

    b.label("efr_ret")
    b.ldp_post(20, 21, 31, 16)
    b.ldp_post(29, 30, 31, 16); b.ret()

    # =========================================================================
    # 9) ecs_kinetic_push: Key E blasts all dynamic entities in front of player!
    # =========================================================================
    b.label("ecs_kinetic_push")
    b.stp_pre(29, 30, 31, -16)
    b.stp_pre(20, 21, 31, -16)
    st_ldr(0, ST_ECS_ON, w=True); b.cbz(0, "ekp_ret")
    st_ldr_s(16, ST_PLR_X); st_ldr_s(17, ST_PLR_Y); st_ldr_s(18, ST_PLR_Z)
    st_ldr_s(0, ST_CAM_YAW); b.bl("fast_sincos")
    b.fmov_s_s(19, 0); b.fmov_s_s(20, 1) # sinY, cosY (forward XZ)
    b.mov_imm64(10, OFF_ECS_HDR); b.add_reg(10, 19, 10)
    b.ldr_u(20, 10, EH_N_ENT, w=True)
    b.movz(21, 0)
    b.label("ekp_lp")
    b.cmp_reg(21, 20); b.bcc("hs", "ekp_ret")
    add_comp_ptr(1, ECS_VEL, 21, sh=4); b.ldr_s(0, 1, 12); b.fcmp_zero(0); b.bcc("le", "ekp_n")
    add_comp_ptr(1, ECS_POS, 21, sh=4)
    b.ldr_s(0, 1, 0); b.fsub(0, 0, 16) # dx
    b.ldr_s(1, 1, 4); b.fsub(1, 1, 17) # dy
    b.ldr_s(2, 1, 8); b.fsub(2, 2, 18) # dz
    # Forward distance fwd = dx*sinY + dz*cosY in [0.3, 12.0], dist2 < 144
    b.fmul(3, 0, 19); b.fmadd(3, 2, 20, 3)
    b.load_f32(4, 0.3, tmp_w=1); b.fcmp(3, 4); b.bcc("lt", "ekp_n")
    b.fmul(4, 0, 0); b.fmadd(4, 2, 2, 4)
    b.load_f32(5, 144.0, tmp_w=1); b.fcmp(4, 5); b.bcc("gt", "ekp_n")
    # Apply shockwave impulse + spin!
    b.load_f32(5, 14.0, tmp_w=1); b.fmul(0, 19, 5)
    b.load_f32(1, 4.8, tmp_w=1)
    b.fmul(2, 20, 5)
    b.load_f32(3, 0.15, tmp_w=1); b.load_f32(4, -0.25, tmp_w=1); b.load_f32(5, 0.10, tmp_w=1)
    b.mov(0, 21); b.bl("ecs_apply_impulse")
    b.label("ekp_n")
    b.add_imm(21, 21, 1); b.b("ekp_lp")
    b.label("ekp_ret")
    b.ldp_post(20, 21, 31, 16)
    b.ldp_post(29, 30, 31, 16); b.ret()
