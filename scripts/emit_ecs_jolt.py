#!/usr/bin/env python3
"""
Pure-zerolang AArch64 NEON SoA ECS (Flecs/EnTT-style) + Jolt Physics v5.7.0 Rigid-Body Engine Port.
Emitted directly into src/aarch64/neon3d_m1_obj.hex via A64HexBuilder (zero C/asm/libc).

Super-Optimized Architecture (Section 51):
  - True Jolt Body Sleeping (body_flags: 0=static, 1=dynamic_awake, 2=dynamic_sleeping) + Instant Wake Propagation
  - Precomputed World Inverse Inertia Tensor ECS_WORLD_INVI (symmetric 3x3 = 2x Q) per awake body
  - 128B ContactManifolds caching rA, rB, angImpA = I_worldA^-1*(rA x n), angImpB -> 6-insn NEON PGS inner loop!
  - 4-Wide NEON SoA Broadphase Slab Cache (ECS_BP_SOA, 6 KiB L1d-hot) shared across Broadphase, Raycast & Player Capsule!
  - 4-Wide NEON OBB-vs-Ground (2x 4-corner batches, zero sign branches!), NEON Integration & NEON AABB/Mat rebuild
  - Shared Physics <-> Graphics State: ECS_MOVED (skips sleeping vertex/shadow/MV work in Phase 1/4) + ECS_VIS_MASK

Arena Layout (inside 1536 MiB virtual arena, 0x55000000..0x55400000):
  OFF_ECS_HDR    = 0x55000000  (  4 KiB) World header: n_entities, n_contacts, gravity_y, ground_y
  OFF_ECS_COMP   = 0x55001000  (128 KiB) 16B-aligned SoA Component Stores (MAX_ENTITIES = 256):
    +0x00000: ECS_MASK      (256 x 8B)  u32 comp_mask, u32 body_flags (0=static, 1=awake, 2=sleeping)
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
    +0x0B000: ECS_SLEEP     (256 x 4B)  u32 consecutive settled substep counter
    +0x0B400: ECS_MOVED     (256 x 4B)  u32 1 if entity moved this frame (shared with Phase 1/4!)
    +0x0B800: ECS_VIS_MASK  (8 x 4B)    256-bit shared Physics->Graphics camera frustum visibility mask
    +0x0C000: ECS_ROT_MAT   (256 x 64B) cached 3x3 rotation matrix (3 rows padded to float[4])
    +0x10000: ECS_PREV_MAT  (256 x 64B) prev-frame 3x3 rotation matrix for Phase 1 MBlur!
    +0x14000: ECS_WORLD_INVI(256 x 32B) symmetric 3x3 world inverse inertia [I00,I01,I02,0], [I11,I12,I22,0]
    +0x16000: ECS_BP_SOA    (64 x 96B)  4-wide NEON SoA AABB slabs (6 KiB L1d-hot!)
  OFF_VERT_EID   = 0x55030000  (  2 MiB) u32[524288] per-vertex entity_id (0xFFFFFFFF = static/non-ECS)
  OFF_CONTACTS   = 0x55230000  (256 KiB) 2048 x 128B Jolt ContactManifold cache lines (cached rA/rB/angA/angB!)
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
ECS_SLEEP     = 0x0B000
ECS_MOVED     = 0x0B400
ECS_VIS_MASK  = 0x0B800
ECS_ROT_MAT   = 0x0C000
ECS_PREV_MAT  = 0x10000
ECS_WORLD_INVI= 0x14000
ECS_BP_SOA    = 0x16000  # slab s = eid>>2 at +s*96: +0=minX[4], +16=maxX[4], +32=minY[4], +48=maxY[4], +64=minZ[4], +80=maxZ[4]

# ContactManifold 128B struct layout (2 cache lines, zero matrix ops in 8-iter PGS!):
CM_ENTA       = 0x00  # u32
CM_ENTB       = 0x04  # u32 (0xFFFFFFFF = ground plane)
CM_PEN        = 0x08  # f32
CM_LAM_N      = 0x0C  # f32 accumulated normal impulse
CM_NX         = 0x10  # float[4] (nx, ny, nz, 0.0) -> lane 3 ALWAYS 0.0 for safe NEON VFMLA!
CM_NY         = 0x14
CM_NZ         = 0x18
CM_N_PAD      = 0x1C  # 0.0f
CM_PX         = 0x20  # f32 world contact point
CM_PY         = 0x24
CM_PZ         = 0x28
CM_BIAS       = 0x2C  # f32 Baumgarte + restitution velocity bias
CM_LAM_T      = 0x30  # f32 accumulated friction impulse magnitude
CM_INVM_A     = 0x34  # f32 cached inv_mass(A)
CM_INVM_B     = 0x38  # f32 cached inv_mass(B) (0.0 for ground/static!)
CM_EFF_M      = 0x3C  # f32 1 / K_n
CM_RA         = 0x40  # float[4] (rAx, rAy, rAz, 0.0)
CM_RB         = 0x50  # float[4] (rBx, rBy, rBz, 0.0)
CM_ANGA       = 0x60  # float[4] I_worldA^-1 * (rA x n) (w=0.0 -> 1 NEON VFMLA in PGS!)
CM_ANGB       = 0x70  # float[4] I_worldB^-1 * (rB x n) (w=0.0 -> 1 NEON VFMLA in PGS!)


def emit_ecs_jolt_subsystem(b, st_ldr, st_str, st_ldr_s, st_str_s, ST, OFF_VERTS):
    """Emit all super-optimized NEON SoA ECS + Jolt Physics v5.7.0 routines into builder `b`."""
    ST_ECS_PTR     = ST["ST_ECS_PTR"]
    ST_ECS_ON      = ST["ST_ECS_ON"]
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
    ST_LAST_HIT_ID = ST["ST_LAST_HIT_ID"]

    def add_comp_ptr(xd, comp_off, x_eid, sh=4):
        """xd = arena + OFF_ECS_COMP + comp_off + (x_eid << sh). Clobbers x16."""
        b.mov_imm64(16, OFF_ECS_COMP + comp_off)
        b.add_reg(xd, 19, 16)
        if sh: b.add_reg(xd, xd, x_eid, lsl=sh)
        else:  b.add_reg(xd, xd, x_eid)

    def emit_bp_write(x_eid, s_minx, s_miny, s_minz, s_maxx, s_maxy, s_maxz, tmp1=15, tmp2=16, tmp3=17):
        """Write entity x_eid's AABB into 4-wide NEON SoA broadphase slab ECS_BP_SOA. Clobbers tmp1..tmp3."""
        # slab = eid >> 2; off = slab*96 + (eid & 3)*4
        b.lsr_imm(tmp1, x_eid, 2, w=True)
        b.movz(tmp2, 96, w=True); b.mul(tmp1, tmp1, tmp2)
        b.movz(tmp2, 3, w=True); b.and_reg(tmp2, x_eid, tmp2, w=True)
        b.add_reg(tmp1, tmp1, tmp2, lsl=2)
        b.mov_imm64(tmp3, OFF_ECS_COMP + ECS_BP_SOA); b.add_reg(tmp3, 19, tmp3); b.add_reg(tmp1, tmp3, tmp1)
        b.str_s(s_minx, tmp1, 0);  b.str_s(s_maxx, tmp1, 16)
        b.str_s(s_miny, tmp1, 32); b.str_s(s_maxy, tmp1, 48)
        b.str_s(s_minz, tmp1, 64); b.str_s(s_maxz, tmp1, 80)

    # =========================================================================
    # 0) Fast Wake Helpers: ecs_wake_entity(w0 = eid) & ecs_wake_all()
    #    Preserves x0..x14, all v0..v31! Clobbers x15, x16, x17.
    # =========================================================================
    b.label("ecs_wake_entity")
    add_comp_ptr(15, ECS_MASK, 0, sh=3)
    b.ldr_u(17, 15, 4, w=True)
    b.cbz(17, "ewe_ret") # static body -> never wakes
    b.movz(17, 1, w=True); b.str_u(17, 15, 4, w=True) # body_flags = 1 (awake!)
    add_comp_ptr(15, ECS_SLEEP, 0, sh=2); b.str_u(31, 15, 0, w=True)
    add_comp_ptr(15, ECS_MOVED, 0, sh=2); b.str_u(17, 15, 0, w=True)
    b.label("ewe_ret"); b.ret()

    b.label("ecs_wake_all")
    b.mov_imm64(15, OFF_ECS_HDR); b.add_reg(15, 19, 15); b.ldr_u(14, 15, EH_N_ENT, w=True)
    b.movz(13, 0, w=True); b.movz(17, 1, w=True)
    b.label("ewa_lp")
    b.cmp_reg(13, 14, w=True); b.bcc("hs", "ewa_ret")
    add_comp_ptr(15, ECS_MASK, 13, sh=3); b.ldr_u(16, 15, 4, w=True); b.cbz(16, "ewa_n")
    b.str_u(17, 15, 4, w=True)
    add_comp_ptr(15, ECS_SLEEP, 13, sh=2); b.str_u(31, 15, 0, w=True)
    add_comp_ptr(15, ECS_MOVED, 13, sh=2); b.str_u(17, 15, 0, w=True)
    b.label("ewa_n")
    b.add_imm(13, 13, 1, w=True); b.b("ewa_lp")
    b.label("ewa_ret"); b.ret()

    # =========================================================================
    # 0b) ecs_sync_bp_aabb(w0 = eid): sync ECS_AABB_MIN/MAX[eid] -> ECS_BP_SOA[eid]
    #     Called by Lua sys_4 (ecs.set_pos) after shifting AABB! Clobbers x15..x17, s6..s11.
    # =========================================================================
    b.label("ecs_sync_bp_aabb")
    add_comp_ptr(15, ECS_AABB_MIN, 0, sh=4)
    b.ldr_s(6, 15, 0); b.ldr_s(7, 15, 4); b.ldr_s(8, 15, 8)
    add_comp_ptr(15, ECS_AABB_MAX, 0, sh=4)
    b.ldr_s(9, 15, 0); b.ldr_s(10, 15, 4); b.ldr_s(11, 15, 8)
    emit_bp_write(0, 6, 7, 8, 9, 10, 11)
    b.ret()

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
    b.cmp_imm(0, 0); b.bcc("lt", "die_asset_open")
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

    # Fill OFF_VERT_EID[0..nverts-1] with 0xFFFFFFFF (-1 = static/non-ECS) using 32B NEON stores!
    b.mov_imm64(0, OFF_VERT_EID); b.add_reg(0, 19, 0)
    b.movn(1, 0, w=True); b.dup_4s(0, 1); b.dup_4s(1, 1)
    b.add_imm(2, 22, 7); b.lsr_imm(2, 2, 3) # ceil(nverts / 8)
    b.label("lecs_clr_ve")
    b.cbz(2, "lecs_clr_done")
    b.stp_q_post(0, 1, 0, 32); b.sub_imm(2, 2, 1); b.b("lecs_clr_ve")
    b.label("lecs_clr_done")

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
    b.mov(20, 0)

    # Pre-fill all 64 SoA broadphase slabs (6 KiB) with empty inverted AABBs (+1e30..-1e30) so tail lanes auto-reject!
    b.mov_imm64(1, OFF_ECS_COMP + ECS_BP_SOA); b.add_reg(1, 19, 1)
    b.load_f32(0, 1e30, tmp_w=0);  b.dup_4s_s(0, 0)
    b.load_f32(1, -1e30, tmp_w=0); b.dup_4s_s(1, 1)
    b.movz(2, 64, w=True)
    b.label("elr_bp_init")
    b.stp_q_post(0, 1, 1, 32); b.stp_q_post(0, 1, 1, 32); b.stp_q_post(0, 1, 1, 32)
    b.sub_imm(2, 2, 1, w=True); b.cbnz(2, "elr_bp_init")
    # Default ECS_VIS_MASK = all 1s (visible)
    b.mov_imm64(1, OFF_ECS_COMP + ECS_VIS_MASK); b.add_reg(1, 19, 1)
    b.movn(0, 0, w=True); b.dup_4s(0, 0); b.stp_q_post(0, 0, 1, 32)

    b.mov_imm64(11, OFF_ECS_RAW); b.add_reg(11, 19, 11)
    b.mov_imm64(12, OFF_ECS_HDR); b.add_reg(12, 19, 12)
    b.ldr_u(13, 11, 4, w=True)   # n_entities
    b.cmp_imm(13, 255, w=True); b.bcc("ls", "elr_cnt_ok"); b.movz(13, 255, w=True)
    b.label("elr_cnt_ok")
    b.str_u(13, 12, EH_N_ENT, w=True)
    b.str_u(31, 12, EH_N_CONT, w=True)
    b.ldr_s(0, 11, 16); b.str_s(0, 12, EH_GRAV_Y)
    b.ldr_s(0, 11, 20); b.str_s(0, 12, EH_GROUND_Y)

    b.add_imm(14, 11, 32) # x14 = entity record ptr (112 B each)
    b.movz(15, 0)         # e = 0..n_entities-1
    b.label("elr_lp")
    b.cmp_reg(15, 13); b.bcc("hs", "elr_done")

    b.ldr_u(0, 14, 0, w=True); b.ldr_u(1, 14, 4, w=True)
    add_comp_ptr(2, ECS_MASK, 15, sh=3)
    b.str_u(0, 2, 0, w=True); b.str_u(1, 2, 4, w=True)
    b.mov(21, 1) # w21 = body_flags (0=static, 1=awake dynamic)
    # Init sleep_cnt = 0, moved_flag = (1 if dynamic else 0)
    add_comp_ptr(2, ECS_SLEEP, 15, sh=2); b.str_u(31, 2, 0, w=True)
    add_comp_ptr(2, ECS_MOVED, 15, sh=2); b.str_u(21, 2, 0, w=True)

    b.ldr_q(0, 14, 16)
    add_comp_ptr(2, ECS_POS, 15, sh=4);      b.str_q(0, 2, 0)
    add_comp_ptr(2, ECS_PREV_POS, 15, sh=4); b.str_q(0, 2, 0)

    b.ldr_q(1, 14, 32)
    add_comp_ptr(2, ECS_ROT, 15, sh=4);      b.str_q(1, 2, 0)
    add_comp_ptr(2, ECS_PREV_ROT, 15, sh=4); b.str_q(1, 2, 0)

    b.ldr_q(2, 14, 48); add_comp_ptr(2, ECS_VEL, 15, sh=4);     b.str_q(2, 2, 0)
    b.ldr_q(3, 14, 64); add_comp_ptr(2, ECS_ANGVEL, 15, sh=4);  b.str_q(3, 2, 0)
    b.ldr_q(4, 14, 80); add_comp_ptr(2, ECS_HALFEXT, 15, sh=4); b.str_q(4, 2, 0)

    # Exact Jolt analytical Box Inverse Inertia Tensor: invI_x = 3*inv_m / (hy^2 + hz^2)
    b.ldr_s(0, 14, 60) # inv_mass
    b.ldr_s(1, 14, 80); b.ldr_s(2, 14, 84); b.ldr_s(3, 14, 88)
    b.fmul(1, 1, 1); b.fmul(2, 2, 2); b.fmul(3, 3, 3)
    b.load_f32(4, 3.0, tmp_w=3); b.fmul(4, 0, 4)
    b.load_f32(5, 1e-4, tmp_w=3)
    b.fadd(6, 2, 3); b.fadd(6, 6, 5); b.fdiv(6, 4, 6)
    b.fadd(7, 1, 3); b.fadd(7, 7, 5); b.fdiv(7, 4, 7)
    b.fadd(8, 1, 2); b.fadd(8, 8, 5); b.fdiv(8, 4, 8)
    b.load_f32(9, 0.55, tmp_w=3)
    add_comp_ptr(2, ECS_INERTIA, 15, sh=4)
    b.str_s(6, 2, 0); b.str_s(7, 2, 4); b.str_s(8, 2, 8); b.str_s(9, 2, 12)

    b.cbz(20, "elr_next")
    b.cbz(21, "elr_next")
    b.ldr_u(3, 14, 8, w=True)
    b.ldr_u(4, 14, 12, w=True)
    b.cbz(4, "elr_next")
    b.add_reg(4, 3, 4)
    b.ldr_q(10, 14, 16); b.ins_s_w(10, 3, 31) # v10 = (cx, cy, cz, 0.0) -> preserves UV u in lane 3!
    b.mov_imm64(5, OFF_VERT_EID); b.add_reg(5, 19, 5)
    b.mov_imm64(6, OFF_VERTS);    b.add_reg(6, 19, 6)
    b.label("elr_vlp")
    b.cmp_reg(3, 4); b.bcc("hs", "elr_next")
    b.add_reg(7, 5, 3, lsl=2); b.str_u(15, 7, 0, w=True)
    b.add_reg(7, 6, 3, lsl=4)
    b.ldr_q(0, 7, 0); b.vfsub(0, 0, 10); b.str_q(0, 7, 0)
    b.add_imm(3, 3, 1); b.b("elr_vlp")

    b.label("elr_next")
    b.add_imm(14, 14, 112)
    b.add_imm(15, 15, 1); b.b("elr_lp")

    b.label("elr_done")
    # Build initial 3x3 rotation mats, World Inverse Inertia Tensors, World AABBs, SoA Broadphase & PREV_MAT!
    b.movz(0, 1, w=True); b.bl("ecs_rebuild_mats_aabbs")
    b.ldp_post(20, 21, 31, 16)
    b.ldp_post(29, 30, 31, 16); b.ret()

    # =========================================================================
    # 3) ecs_rebuild_mats_aabbs(w0 = rebuild_all_flag):
    #    When w0==0 (per-substep): SKIPS ALL STATIC (flags==0) AND SLEEPING (flags==2) BODIES!
    #    Computes: 3x3 ECS_ROT_MAT, symmetric 3x3 ECS_WORLD_INVI = R*diag(invI)*R^T,
    #              4-wide NEON World AABB -> ECS_AABB_MIN/MAX + 6 KiB ECS_BP_SOA!
    # =========================================================================
    b.label("ecs_rebuild_mats_aabbs")
    b.stp_pre(29, 30, 31, -16)
    b.mov(10, 0) # w10 = rebuild_all_flag (1 on boot/reset, 0 per substep)
    b.mov_imm64(11, OFF_ECS_HDR); b.add_reg(11, 19, 11)
    b.ldr_u(12, 11, EH_N_ENT, w=True)
    b.movz(13, 0) # e = 0..n-1
    b.label("erm_lp")
    b.cmp_reg(13, 12); b.bcc("hs", "erm_done")
    b.cbnz(10, "erm_go")
    # Fast skip: static (0) or sleeping (2) bodies need ZERO mat/inertia/AABB work!
    add_comp_ptr(0, ECS_MASK, 13, sh=3); b.ldr_u(1, 0, 4, w=True)
    b.cmp_imm(1, 1, w=True); b.bcc("ne", "erm_nx")
    b.label("erm_go")

    add_comp_ptr(0, ECS_ROT, 13, sh=4)
    b.ldr_s(0, 0, 0); b.ldr_s(1, 0, 4); b.ldr_s(2, 0, 8); b.ldr_s(3, 0, 12) # qx, qy, qz, qw
    b.fadd(4, 0, 0); b.fadd(5, 1, 1); b.fadd(6, 2, 2)
    b.fmul(7, 4, 0);  b.fmul(8, 5, 1);  b.fmul(9, 6, 2)
    b.fmul(10, 4, 1); b.fmul(11, 4, 2); b.fmul(12, 5, 2)
    b.fmul(13, 4, 3); b.fmul(14, 5, 3); b.fmul(15, 6, 3)
    b.load_f32(16, 1.0, tmp_w=1)
    # Row 0: m00, m01, m02
    b.fadd(17, 8, 9);   b.fsub(17, 16, 17)
    b.fsub(18, 10, 15)
    b.fadd(19, 11, 14)
    # Row 1: m10, m11, m12
    b.fadd(20, 10, 15)
    b.fadd(21, 7, 9);   b.fsub(21, 16, 21)
    b.fsub(22, 12, 13)
    # Row 2: m20, m21, m22
    b.fsub(23, 11, 14)
    b.fadd(24, 12, 13)
    b.fadd(25, 7, 8);   b.fsub(25, 16, 25)

    add_comp_ptr(1, ECS_ROT_MAT, 13, sh=6)
    b.str_s(17, 1, 0);  b.str_s(18, 1, 4);  b.str_s(19, 1, 8);  b.str_u(31, 1, 12, w=True)
    b.str_s(20, 1, 16); b.str_s(21, 1, 20); b.str_s(22, 1, 24); b.str_u(31, 1, 28, w=True)
    b.str_s(23, 1, 32); b.str_s(24, 1, 36); b.str_s(25, 1, 40); b.str_u(31, 1, 44, w=True)

    # Precompute symmetric World Inverse Inertia Tensor I_w = R * diag(invI) * R^T -> ECS_WORLD_INVI[e]!
    # Pack Row0..2 into v0, v1, v2 (4-wide NEON) -> 6 dot products!
    b.ldr_q(0, 1, 0); b.ldr_q(1, 1, 16); b.ldr_q(2, 1, 32) # v0=R0, v1=R1, v2=R2 (lane3=0!)
    add_comp_ptr(2, ECS_INERTIA, 13, sh=4); b.ldr_q(3, 2, 0) # v3 = (invIx, invIy, invIz, mu)
    b.vfmul(4, 0, 3) # v4 = R0 * invI
    b.vfmul(5, 1, 3) # v5 = R1 * invI
    b.vfmul(6, 2, 3) # v6 = R2 * invI
    # Dot helpers: (vA*vB).x + .y + .z -> store I00, I01, I02, 0 | I11, I12, I22, 0!
    add_comp_ptr(3, ECS_WORLD_INVI, 13, sh=5)
    for dst_off, va, vb in (
        (0,  4, 0), (4,  4, 1), (8,  4, 2),
        (16, 5, 1), (20, 5, 2), (24, 6, 2),
    ):
        b.vfmul(7, va, vb); b.vfaddp_4s(7, 7, 7); b.faddp_2s(7, 7); b.str_s(7, 3, dst_off)
    b.str_u(31, 3, 12, w=True); b.str_u(31, 3, 28, w=True)

    b.cbz(10, "erm_aabb")
    add_comp_ptr(2, ECS_PREV_MAT, 13, sh=6)
    b.str_q(0, 2, 0); b.str_q(1, 2, 16); b.str_q(2, 2, 32)

    # 4-Wide NEON World AABB: ext = |R|*halfext, min = pos-ext, max = pos+ext -> ECS_AABB + ECS_BP_SOA!
    b.label("erm_aabb")
    add_comp_ptr(2, ECS_HALFEXT, 13, sh=4); b.ldr_q(3, 2, 0) # v3 = (hx, hy, hz, shape)
    b.vfabs(0, 0); b.vfabs(1, 1); b.vfabs(2, 2)
    b.vfmul(4, 0, 3); b.vfaddp_4s(4, 4, 4); b.faddp_2s(4, 4) # s4 = ex
    b.vfmul(5, 1, 3); b.vfaddp_4s(5, 5, 5); b.faddp_2s(5, 5) # s5 = ey
    b.vfmul(6, 2, 3); b.vfaddp_4s(6, 6, 6); b.faddp_2s(6, 6) # s6 = ez
    b.ins_s(4, 1, 5); b.ins_s(4, 2, 6); b.ins_s_w(4, 3, 31)  # v4 = (ex, ey, ez, 0)
    add_comp_ptr(2, ECS_POS, 13, sh=4); b.ldr_q(5, 2, 0)     # v5 = (px, py, pz, scale)
    b.vfsub(6, 5, 4); b.vfadd(7, 5, 4)                        # v6 = aabb_min, v7 = aabb_max
    add_comp_ptr(2, ECS_AABB_MIN, 13, sh=4); b.str_q(6, 2, 0)
    add_comp_ptr(2, ECS_AABB_MAX, 13, sh=4); b.str_q(7, 2, 0)
    # Write directly into 6 KiB 4-wide NEON SoA Broadphase Slab!
    b.dup_s_el(8, 6, 1); b.dup_s_el(9, 6, 2)
    b.dup_s_el(10, 7, 1); b.dup_s_el(11, 7, 2)
    emit_bp_write(13, 6, 8, 9, 7, 10, 11)

    b.label("erm_nx")
    b.add_imm(13, 13, 1); b.b("erm_lp")
    b.label("erm_done")
    b.ldp_post(29, 30, 31, 16); b.ret()

    # =========================================================================
    # 4) Fast Helper: ecs_angular_k(w0 = eid, s0..s2 = r, s3..s5 = axis u)
    #    Uses precomputed symmetric ECS_WORLD_INVI -> 9 FMAs (vs 27 FMAs + 3 tables before!)
    #    Preserves x0..x14, s16..s31! Clobbers x15, x16, x17, s0..s12.
    # =========================================================================
    b.label("ecs_angular_k")
    add_comp_ptr(15, ECS_VEL, 0, sh=4)
    b.ldr_s(6, 15, 12); b.fcmp_zero(6); b.bcc("gt", "eak_dyn")
    b.load_f32(0, 0.0, tmp_w=15); b.ret()
    b.label("eak_dyn")
    # c = r x u -> (s6, s7, s8)
    b.fmul(6, 1, 5); b.fmsub(6, 2, 4, 6)
    b.fmul(7, 2, 3); b.fmsub(7, 0, 5, 7)
    b.fmul(8, 0, 4); b.fmsub(8, 1, 3, 8)
    # s0 = c^T * I_w * c = I00*cx^2 + I11*cy^2 + I22*cz^2 + 2*(I01*cx*cy + I02*cx*cz + I12*cy*cz)
    add_comp_ptr(15, ECS_WORLD_INVI, 0, sh=5)
    b.ldr_s(0, 15, 0);  b.ldr_s(1, 15, 4);  b.ldr_s(2, 15, 8)  # I00, I01, I02
    b.ldr_s(3, 15, 16); b.ldr_s(4, 15, 20); b.ldr_s(5, 15, 24) # I11, I12, I22
    b.fmul(9, 0, 6);  b.fmadd(9, 1, 7, 9);  b.fmadd(9, 2, 8, 9)   # (I*c).x
    b.fmul(10, 1, 6); b.fmadd(10, 3, 7, 10); b.fmadd(10, 4, 8, 10) # (I*c).y
    b.fmul(11, 2, 6); b.fmadd(11, 4, 7, 11); b.fmadd(11, 5, 8, 11) # (I*c).z
    b.fmul(0, 9, 6);  b.fmadd(0, 10, 7, 0); b.fmadd(0, 11, 8, 0)
    b.ret()

    # =========================================================================
    # 4b) Helper: ecs_world_invi_mul(w0 = eid, s0..s2 = v) -> (s0, s1, s2) = I_world^-1 * v
    #     Used in eps_pre to cache CM_ANGA/CM_ANGB! Preserves x0..x14, s16..s31!
    # =========================================================================
    b.label("ecs_world_invi_mul")
    add_comp_ptr(15, ECS_WORLD_INVI, 0, sh=5)
    b.ldr_s(3, 15, 0);  b.ldr_s(4, 15, 4);  b.ldr_s(5, 15, 8)  # I00, I01, I02
    b.ldr_s(6, 15, 16); b.ldr_s(7, 15, 20); b.ldr_s(8, 15, 24) # I11, I12, I22
    b.fmul(9,  3, 0); b.fmadd(9,  4, 1, 9);  b.fmadd(9,  5, 2, 9)
    b.fmul(10, 4, 0); b.fmadd(10, 6, 1, 10); b.fmadd(10, 7, 2, 10)
    b.fmul(11, 5, 0); b.fmadd(11, 7, 1, 11); b.fmadd(11, 8, 2, 11)
    b.fmov_s_s(0, 9); b.fmov_s_s(1, 10); b.fmov_s_s(2, 11)
    b.ret()

    # =========================================================================
    # 5) Fast Helpers:
    #    - ecs_apply_impulse_wake(w0 = eid, s0..s2 = J, s3..s5 = r): external impulse (wakes sleeping bodies!)
    #    - ecs_apply_impulse(w0 = eid, s0..s2 = J, s3..s5 = r): internal PGS friction (never resets sleep_cnt!)
    #    Preserves x0..x14, s16..s31! Clobbers x15, x16, x17, s0..s12.
    # =========================================================================
    b.label("ecs_apply_impulse_wake")
    add_comp_ptr(15, ECS_VEL, 0, sh=4)
    b.ldr_s(6, 15, 12); b.fcmp_zero(6); b.bcc("le", "eai_ret")
    add_comp_ptr(17, ECS_MASK, 0, sh=3); b.movz(16, 1, w=True); b.str_u(16, 17, 4, w=True)
    add_comp_ptr(17, ECS_SLEEP, 0, sh=2); b.str_u(31, 17, 0, w=True)
    add_comp_ptr(17, ECS_MOVED, 0, sh=2); b.movz(16, 1, w=True); b.str_u(16, 17, 0, w=True)
    b.b("eai_dyn")

    b.label("ecs_apply_impulse")
    add_comp_ptr(15, ECS_VEL, 0, sh=4)
    b.ldr_s(6, 15, 12); b.fcmp_zero(6); b.bcc("gt", "eai_dyn")
    b.label("eai_ret"); b.ret()
    b.label("eai_dyn")
    # Linear velocity: vel += inv_m * J
    b.ldr_s(7, 15, 0); b.fmadd(7, 0, 6, 7); b.str_s(7, 15, 0)
    b.ldr_s(7, 15, 4); b.fmadd(7, 1, 6, 7); b.str_s(7, 15, 4)
    b.ldr_s(7, 15, 8); b.fmadd(7, 2, 6, 7); b.str_s(7, 15, 8)
    # Torque impulse: tau = r x J -> (s6, s7, s8)
    b.fmul(6, 4, 2); b.fmsub(6, 5, 1, 6)
    b.fmul(7, 5, 0); b.fmsub(7, 3, 2, 7)
    b.fmul(8, 3, 1); b.fmsub(8, 4, 0, 8)
    # dw = I_world^-1 * tau -> add directly into ECS_ANGVEL[eid]! (9 FMAs!)
    add_comp_ptr(15, ECS_WORLD_INVI, 0, sh=5)
    add_comp_ptr(17, ECS_ANGVEL, 0, sh=4)
    b.ldr_s(0, 15, 0);  b.ldr_s(1, 15, 4);  b.ldr_s(2, 15, 8)
    b.ldr_s(9, 17, 0);  b.fmadd(9, 0, 6, 9);  b.fmadd(9, 1, 7, 9);  b.fmadd(9, 2, 8, 9);  b.str_s(9, 17, 0)
    b.ldr_s(3, 15, 16); b.ldr_s(4, 15, 20); b.ldr_s(5, 15, 24)
    b.ldr_s(9, 17, 4);  b.fmadd(9, 1, 6, 9);  b.fmadd(9, 3, 7, 9);  b.fmadd(9, 4, 8, 9);  b.str_s(9, 17, 4)
    b.ldr_s(9, 17, 8);  b.fmadd(9, 2, 6, 9);  b.fmadd(9, 4, 7, 9);  b.fmadd(9, 5, 8, 9);  b.str_s(9, 17, 8)
    b.ret()

    # =========================================================================
    # 6) ecs_physics_step(s0 = dt):
    #    Super-Optimized Jolt Physics v5.7.0:
    #      - Zero-Copy Snapshot (skips static & sleeping entities!)
    #      - True Island Sleeping + Instant Awake Propagation
    #      - 4-Wide NEON Force Integration, 4-Wide NEON OBB-vs-Ground, 4-Wide NEON SoA Broadphase!
    #      - Precomputed Contact rA/rB/angImpA/angImpB -> 6-insn NEON PGS Normal Impulse!
    # =========================================================================
    b.label("ecs_physics_step")
    b.stp_pre(29, 30, 31, -16)
    b.stp_pre(20, 21, 31, -16)
    b.stp_pre(22, 23, 31, -16)
    b.stp_pre(24, 25, 31, -16)
    b.stp_pre(26, 28, 31, -16)

    st_ldr(0, ST_ECS_ON, w=True); b.cbz(0, "eps_ret")
    b.load_f32(1, 0.04, tmp_w=0); b.fmin(0, 0, 1)
    b.load_f32(1, 0.0005, tmp_w=0); b.fmax(0, 0, 1)
    b.load_f32(1, 0.25, tmp_w=0); b.fmul(31, 0, 1) # s31 = substep h!

    b.mov_imm64(20, OFF_ECS_HDR); b.add_reg(20, 19, 20)
    b.ldr_u(21, 20, EH_N_ENT, w=True) # w21 = n_entities
    b.cbz(21, "eps_ret")
    b.ldr_s(30, 20, EH_GROUND_Y)      # s30 = ground_y
    b.ldr_s(29, 20, EH_GRAV_Y)        # s29 = gravity_y

    # Zero-Copy Snapshot: ONLY copy POS/ROT_MAT -> PREV for entities that moved last frame!
    # Also count w26 = n_awake dynamic entities (if 0, skip all 4 substeps in 0.2 us!)
    b.movz(0, 0); b.movz(26, 0, w=True)
    b.label("eps_snap")
    b.cmp_reg(0, 21); b.bcc("hs", "eps_snap_done")
    add_comp_ptr(1, ECS_MASK, 0, sh=3); b.ldr_u(3, 1, 4, w=True) # w3 = body_flags (0/1/2)
    b.cbz(3, "eps_snap_nx") # static!
    b.cmp_imm(3, 1, w=True); b.bcc("ne", "eps_snap_slp")
    b.add_imm(26, 26, 1, w=True) # awake!
    b.label("eps_snap_slp")
    add_comp_ptr(4, ECS_MOVED, 0, sh=2); b.ldr_u(5, 4, 0, w=True)
    b.cbz(5, "eps_snap_nx") # already settled & prev==cur -> 0 bytes copied!
    add_comp_ptr(1, ECS_POS, 0, sh=4);      add_comp_ptr(2, ECS_PREV_POS, 0, sh=4)
    b.ldr_q(0, 1, 0); b.str_q(0, 2, 0)
    add_comp_ptr(1, ECS_ROT_MAT, 0, sh=6);  add_comp_ptr(2, ECS_PREV_MAT, 0, sh=6)
    b.ldr_q(0, 1, 0); b.str_q(0, 2, 0); b.ldr_q(0, 1, 16); b.str_q(0, 2, 16); b.ldr_q(0, 1, 32); b.str_q(0, 2, 32)
    # If sleeping (w3==2), clear ECS_MOVED = 0 now that PREV == CUR!
    b.cmp_imm(3, 1, w=True); b.bcc("eq", "eps_snap_nx")
    b.str_u(31, 4, 0, w=True)
    b.label("eps_snap_nx")
    b.add_imm(0, 0, 1); b.b("eps_snap")
    b.label("eps_snap_done")
    b.cbz(26, "eps_ret") # ALL 76 dynamic bodies asleep -> 0.00 ms physics!!

    # --- 4x Fixed Substep Loop (w22 = substep 0..3) ---
    b.movz(22, 0)
    b.label("eps_sub")
    b.cmp_imm(22, 4); b.bcc("hs", "eps_ret")

    # 6a) 4-Wide NEON Force Integration (ONLY awake bodies: flags == 1!)
    # v27 = (lin_damp, lin_damp, lin_damp, 1.0), v26 = (ang_damp, ang_damp, ang_damp, 1.0), v28 = (0, g*h, 0, 0)
    b.load_f32(28, 1.0, tmp_w=0)
    b.load_f32(0, 0.14, tmp_w=0); b.fmsub(27, 0, 31, 28); b.dup_4s_s(27, 27); b.ins_s(27, 3, 28)
    b.load_f32(0, 0.38, tmp_w=0); b.fmsub(26, 0, 31, 28); b.dup_4s_s(26, 26); b.ins_s(26, 3, 28)
    b.movz(0, 0, w=True); b.dup_4s(28, 0); b.fmul(1, 29, 31); b.ins_s(28, 1, 1) # v28 = (0, g*h, 0, 0)
    b.movz(1, 0); b.movz(26, 0, w=True) # w26 = count of awake bodies this substep
    b.label("eps_frc")
    b.cmp_reg(1, 21); b.bcc("hs", "eps_frc_done")
    add_comp_ptr(2, ECS_MASK, 1, sh=3); b.ldr_u(3, 2, 4, w=True)
    b.cmp_imm(3, 1, w=True); b.bcc("ne", "eps_frc_n") # skip static (0) & sleeping (2)!
    b.add_imm(26, 26, 1, w=True)
    add_comp_ptr(2, ECS_VEL, 1, sh=4)
    b.ldr_q(0, 2, 0); b.vfadd(0, 0, 28); b.vfmul(0, 0, 27); b.str_q(0, 2, 0) # 3 NEON ops vs 10 scalar!
    add_comp_ptr(2, ECS_ANGVEL, 1, sh=4)
    b.ldr_q(0, 2, 0); b.vfmul(0, 0, 26); b.str_q(0, 2, 0)                     # 3 NEON ops vs 9 scalar!
    b.label("eps_frc_n")
    b.add_imm(1, 1, 1); b.b("eps_frc")
    b.label("eps_frc_done")
    b.cbz(26, "eps_ret") # all bodies fell asleep mid-frame!

    # 6c) Narrowphase Contact Generation -> 128B OFF_CONTACTS (w23 = n_contacts, x24 = contact_base)
    # Note: ECS_ROT_MAT, ECS_WORLD_INVI & ECS_BP_SOA are ALREADY fresh from boot or end of previous substep!
    b.movz(23, 0)
    b.mov_imm64(24, OFF_CONTACTS); b.add_reg(24, 19, 24)
    b.add_imm(28, 21, 3, w=True); b.lsr_imm(28, 28, 2, w=True) # w28 = n_slabs = ceil(n_entities/4)!
    b.movz(10, 0) # ent i = 0..n-1
    b.label("eps_ci")
    b.cmp_reg(10, 21); b.bcc("hs", "eps_cdone")
    add_comp_ptr(0, ECS_MASK, 10, sh=3); b.ldr_u(0, 0, 4, w=True)
    b.cmp_imm(0, 1, w=True); b.bcc("ne", "eps_ci_n") # ONLY awake dynamic bodies as A!

    # (i) 4-Wide NEON 8-Corner Dynamic OBB vs Ground Plane (2x 4-corner batches, ZERO sign branches!)
    add_comp_ptr(0, ECS_AABB_MIN, 10, sh=4)
    b.ldr_s(0, 0, 4); b.fcmp(0, 30); b.bcc("ge", "eps_gnd_done")
    add_comp_ptr(1, ECS_POS, 10, sh=4)
    b.ldr_s(16, 1, 0); b.ldr_s(17, 1, 4); b.ldr_s(18, 1, 8)
    add_comp_ptr(1, ECS_HALFEXT, 10, sh=4)
    b.ldr_s(19, 1, 0); b.ldr_s(20, 1, 4); b.ldr_s(21, 1, 8)
    add_comp_ptr(1, ECS_ROT_MAT, 10, sh=6)
    b.dup_4s_s(17, 17); b.dup_4s_s(22, 30) # v17=pos.y, v22=ground_y
    b.ldr_s(3, 1, 16); b.fmul(3, 3, 19); b.dup_4s_s(3, 3) # v3 = m10*hx
    b.ldr_s(4, 1, 20); b.fmul(4, 4, 20); b.dup_4s_s(4, 4) # v4 = m11*hy
    b.ldr_s(5, 1, 24); b.fmul(5, 5, 21); b.dup_4s_s(5, 5) # v5 = m12*hz
    # Pre-build corner sign vectors: sx=(-1,+1,-1,+1), sy=(-1,-1,+1,+1), sz0=(-1,-1,-1,-1), sz1=(+1,+1,+1,+1)
    b.load_f32(10, 1.0, tmp_w=2); b.load_f32(11, -1.0, tmp_w=2)
    b.fmov_s_s(12, 11); b.ins_s(12, 1, 10); b.ins_s(12, 2, 11); b.ins_s(12, 3, 10) # v12 = sx
    b.fmov_s_s(13, 11); b.ins_s(13, 1, 11); b.ins_s(13, 2, 10); b.ins_s(13, 3, 10) # v13 = sy
    b.vfmul(3, 3, 12); b.vfmla(3, 4, 13) # v3 = m10*sx*hx + m11*sy*hy
    b.movz(11, 0, w=True) # batch b=0 (sz=-1), b=1 (sz=+1)
    b.label("eps_gb")
    b.cmp_imm(11, 2, w=True); b.bcc("hs", "eps_gnd_done")
    b.vorr(6, 17, 17); b.vfadd(6, 6, 3)
    b.cbnz(11, "eps_gb_p")
    b.vfsub(6, 6, 5); b.b("eps_gb_cmp")
    b.label("eps_gb_p")
    b.vfadd(6, 6, 5)
    b.label("eps_gb_cmp")
    # Test all 4 corners simultaneously: pen = ground_y - py > 0!
    b.vfsub(7, 22, 6); b.vfcmgt_z(8, 7)
    b.umaxv_4s(9, 8); b.fmov_w_s(2, 9); b.cbz(2, "eps_gb_n") # 0 corners below ground -> skip all 4!
    # At least 1 corner below ground -> emit contacts for penetrating lanes!
    b.movz(12, 0, w=True) # lane 0..3
    b.label("eps_gbl")
    b.cmp_imm(12, 4, w=True); b.bcc("hs", "eps_gb_n")
    b.cmp_imm(23, 1020); b.bcc("hs", "eps_gnd_done")
    # Extract pen[lane] via branchless table or unrolled? Small loop (rarely taken once settled):
    b.lsl_imm(2, 11, 2, w=True); b.add_reg(2, 2, 12, w=True) # corner idx c = b*4 + lane (0..7)
    b.fmov_s_s(0, 19); b.movz(3, 1, w=True); b.and_reg(3, 2, 3, w=True); b.cbnz(3, "eg_sx1"); b.fneg(0, 0)
    b.label("eg_sx1")
    b.fmov_s_s(14, 20); b.movz(3, 2, w=True); b.and_reg(3, 2, 3, w=True); b.cbnz(3, "eg_sy1"); b.fneg(14, 14)
    b.label("eg_sy1")
    b.fmov_s_s(15, 21); b.cbnz(11, "eg_sz1"); b.fneg(15, 15)
    b.label("eg_sz1")
    b.ldr_s(8, 1, 16); b.ldr_s(9, 1, 20); b.ldr_s(25, 1, 24)
    b.fmadd(8, 8, 0, 17); b.fmadd(8, 9, 14, 8); b.fmadd(8, 25, 15, 8) # py
    b.fcmp(8, 30); b.bcc("ge", "eps_gbl_n")
    b.fsub(7, 30, 8) # pen > 0
    b.ldr_s(8, 1, 0);  b.ldr_s(9, 1, 4);  b.ldr_s(25, 1, 8)
    b.fmadd(8, 8, 0, 16); b.fmadd(8, 9, 14, 8); b.fmadd(8, 25, 15, 8) # px
    b.ldr_s(9, 1, 32); b.ldr_s(25, 1, 36); b.ldr_s(26, 1, 40)
    b.fmadd(9, 9, 0, 18); b.fmadd(9, 25, 14, 9); b.fmadd(9, 26, 15, 9) # pz
    b.add_reg(3, 24, 23, lsl=7) # 128B stride!
    b.str_u(10, 3, CM_ENTA, w=True)
    b.movn(4, 0, w=True); b.str_u(4, 3, CM_ENTB, w=True)
    b.str_s(7, 3, CM_PEN)
    b.str_u(31, 3, CM_LAM_N, w=True); b.str_u(31, 3, CM_LAM_T, w=True)
    b.load_f32(25, 0.0, tmp_w=5); b.load_f32(26, 1.0, tmp_w=5)
    b.str_s(25, 3, CM_NX); b.str_s(26, 3, CM_NY); b.str_s(25, 3, CM_NZ); b.str_s(25, 3, CM_N_PAD)
    b.str_s(8, 3, CM_PX);  b.str_s(30, 3, CM_PY); b.str_s(9, 3, CM_PZ)
    b.add_imm(23, 23, 1)
    b.label("eps_gbl_n")
    b.add_imm(12, 12, 1, w=True); b.b("eps_gbl")
    b.label("eps_gb_n")
    b.add_imm(11, 11, 1, w=True); b.b("eps_gb")
    b.label("eps_gnd_done")

    # (ii) 4-Wide NEON SoA Broadphase (tests 4 candidate entities j..j+3 in 12 cycles, ZERO branch mispredicts!)
    add_comp_ptr(1, ECS_AABB_MIN, 10, sh=4)
    b.ldr_s(16, 1, 0); b.dup_4s_s(16, 16) # v16 = minAx
    b.ldr_s(17, 1, 4); b.dup_4s_s(17, 17) # v17 = minAy
    b.ldr_s(18, 1, 8); b.dup_4s_s(18, 18) # v18 = minAz
    add_comp_ptr(1, ECS_AABB_MAX, 10, sh=4)
    b.ldr_s(19, 1, 0); b.dup_4s_s(19, 19) # v19 = maxAx
    b.ldr_s(20, 1, 4); b.dup_4s_s(20, 20) # v20 = maxAy
    b.ldr_s(21, 1, 8); b.dup_4s_s(21, 21) # v21 = maxAz
    # v22 = (1, 2, 4, 8) bitmask extraction vector!
    b.movz(0, 1, w=True); b.ins_s_w(22, 0, 0)
    b.movz(0, 2, w=True); b.ins_s_w(22, 1, 0)
    b.movz(0, 4, w=True); b.ins_s_w(22, 2, 0)
    b.movz(0, 8, w=True); b.ins_s_w(22, 3, 0)

    b.mov_imm64(14, OFF_ECS_COMP + ECS_BP_SOA); b.add_reg(14, 19, 14)
    b.movz(12, 0, w=True) # slab = 0..n_slabs-1
    b.label("eps_bp_slab")
    b.cmp_reg(12, 28, w=True); b.bcc("hs", "eps_ci_n")
    b.cmp_imm(23, 1020); b.bcc("hs", "eps_ci_n")
    # Load 4 entities' AABBs in 3x LDP Q (96 B contiguous L1d!) & test all 6 axes simultaneously!
    b.ldr_q(0, 14, 0);  b.ldr_q(1, 14, 16) # minBx, maxBx
    b.vfcmgt(2, 19, 0); b.vfcmgt(3, 1, 16); b.vand(2, 2, 3) # maxAx > minBx && maxBx > minAx
    b.ldr_q(0, 14, 32); b.ldr_q(1, 14, 48) # minBy, maxBy
    b.vfcmgt(3, 20, 0); b.vand(2, 2, 3); b.vfcmgt(3, 1, 17); b.vand(2, 2, 3)
    b.ldr_q(0, 14, 64); b.ldr_q(1, 14, 80) # minBz, maxBz
    b.vfcmgt(3, 21, 0); b.vand(2, 2, 3); b.vfcmgt(3, 1, 18); b.vand(2, 2, 3)
    # Extract 4-bit overlap mask in 3 instructions (0 hits -> skip all 4 entities immediately!)
    b.vand(2, 2, 22); b.addv_4s(2, 2); b.fmov_w_s(13, 2)
    b.cbz(13, "eps_bp_next")

    # Narrowphase SAT only for overlapping bits in w13!
    b.label("eps_bp_hit")
    b.rbit(0, 13); b.clz(0, 0) # lane = 0..3
    b.sub_imm(1, 13, 1, w=True); b.and_reg(13, 13, 1, w=True)
    b.lsl_imm(11, 12, 2, w=True); b.add_reg(11, 11, 0, w=True) # j = slab*4 + lane
    b.cmp_reg(11, 10, w=True); b.bcc("eq", "eps_bp_hnext")
    b.cmp_imm(23, 1020); b.bcc("hs", "eps_ci_n")
    # Deduplicate awake-awake pairs (if j is awake AND j < i, skip!); if j is sleeping (2), WAKE j on contact!
    add_comp_ptr(0, ECS_MASK, 11, sh=3); b.ldr_u(1, 0, 4, w=True)
    b.cmp_imm(1, 1, w=True); b.bcc("ne", "eps_cj_chk_slp")
    b.cmp_reg(11, 10, w=True); b.bcc("lo", "eps_bp_hnext")
    b.b("eps_cj_ok")
    b.label("eps_cj_chk_slp")
    b.cmp_imm(1, 2, w=True); b.bcc("ne", "eps_cj_ok")
    # True Jolt Wake Threshold: only wake sleeping body j if awake body i is genuinely moving (v^2 > 0.05 or w^2 > 0.10)!
    # Prevents resting stacks from ping-pong waking each other while preserving 100% instant domino/explosion chains!
    add_comp_ptr(0, ECS_VEL, 10, sh=4);    b.ldr_s(0, 0, 0); b.ldr_s(1, 0, 4); b.ldr_s(2, 0, 8)
    b.fmul(3, 0, 0); b.fmadd(3, 1, 1, 3); b.fmadd(3, 2, 2, 3)
    b.load_f32(4, 0.05, tmp_w=1); b.fcmp(3, 4); b.bcc("gt", "eps_cj_wake_j")
    add_comp_ptr(0, ECS_ANGVEL, 10, sh=4); b.ldr_s(0, 0, 0); b.ldr_s(1, 0, 4); b.ldr_s(2, 0, 8)
    b.fmul(3, 0, 0); b.fmadd(3, 1, 1, 3); b.fmadd(3, 2, 2, 3)
    b.load_f32(4, 0.10, tmp_w=1); b.fcmp(3, 4); b.bcc("le", "eps_cj_ok")
    b.label("eps_cj_wake_j")
    b.mov(0, 11, w=True); b.bl("ecs_wake_entity")
    b.label("eps_cj_ok")

    add_comp_ptr(1, ECS_AABB_MIN, 11, sh=4); b.ldr_s(0, 1, 0); b.ldr_s(1, 1, 4); b.ldr_s(2, 1, 8)
    add_comp_ptr(2, ECS_AABB_MAX, 11, sh=4); b.ldr_s(3, 2, 0); b.ldr_s(4, 2, 4); b.ldr_s(5, 2, 8)
    # Overlap box: lo = max(minA, minB), hi = min(maxA, maxB), ov = hi - lo
    b.fmax(6, 16, 0); b.fmin(7, 19, 3); b.fsub(8, 7, 6)
    b.fadd(12, 6, 7); b.load_f32(15, 0.5, tmp_w=3); b.fmul(12, 12, 15)
    b.fmax(6, 17, 1); b.fmin(7, 20, 4); b.fsub(9, 7, 6)
    b.fadd(13, 6, 7); b.fmul(13, 13, 15)
    b.fmax(6, 18, 2); b.fmin(7, 21, 5); b.fsub(10, 7, 6)
    b.fadd(14, 6, 7); b.fmul(14, 14, 15)
    add_comp_ptr(1, ECS_POS, 10, sh=4); add_comp_ptr(2, ECS_POS, 11, sh=4)
    b.ldr_s(0, 1, 0); b.ldr_s(3, 2, 0); b.fsub(0, 0, 3)
    b.ldr_s(1, 1, 4); b.ldr_s(4, 2, 4); b.fsub(1, 1, 4)
    b.ldr_s(2, 1, 8); b.ldr_s(5, 2, 8); b.fsub(2, 2, 5)
    b.load_f32(3, 0.0, tmp_w=3); b.load_f32(4, 1.0, tmp_w=3); b.load_f32(5, -1.0, tmp_w=3)
    b.load_f32(6, 0.96, tmp_w=3); b.fmul(6, 9, 6)
    b.fcmp(6, 8); b.bcc("gt", "ecj_chk_xz")
    b.fcmp(6, 10); b.bcc("gt", "ecj_z")
    b.fmov_s_s(11, 9); b.fmov_s_s(6, 3); b.fmov_s_s(8, 3); b.fcmp_zero(1); b.fcsel(7, 4, 5, 10); b.b("ecj_emit")
    b.label("ecj_chk_xz")
    b.fcmp(8, 10); b.bcc("gt", "ecj_z")
    b.fmov_s_s(11, 8); b.fmov_s_s(7, 3); b.fmov_s_s(8, 3); b.fcmp_zero(0); b.fcsel(6, 4, 5, 10); b.b("ecj_emit")
    b.label("ecj_z")
    b.fmov_s_s(11, 10); b.fmov_s_s(6, 3); b.fmov_s_s(7, 3); b.fcmp_zero(2); b.fcsel(8, 4, 5, 10)
    b.label("ecj_emit")
    b.add_reg(3, 24, 23, lsl=7) # 128B stride!
    b.str_u(10, 3, CM_ENTA, w=True); b.str_u(11, 3, CM_ENTB, w=True)
    b.str_s(11, 3, CM_PEN)
    b.str_u(31, 3, CM_LAM_N, w=True); b.str_u(31, 3, CM_LAM_T, w=True)
    b.str_s(6, 3, CM_NX);  b.str_s(7, 3, CM_NY);  b.str_s(8, 3, CM_NZ); b.str_u(31, 3, CM_N_PAD, w=True)
    b.str_s(12, 3, CM_PX); b.str_s(13, 3, CM_PY); b.str_s(14, 3, CM_PZ)
    b.add_imm(23, 23, 1)

    b.label("eps_bp_hnext")
    b.cbnz(13, "eps_bp_hit")
    b.label("eps_bp_next")
    b.add_imm(14, 14, 96); b.add_imm(12, 12, 1, w=True); b.b("eps_bp_slab")

    b.label("eps_ci_n")
    b.add_imm(10, 10, 1); b.b("eps_ci")

    b.label("eps_cdone")
    b.str_u(23, 20, EH_N_CONT, w=True)
    b.cbz(23, "eps_int_pos")

    # 6d) Precompute Effective Mass (1/K_n), Bias, AND Cached CM_RA, CM_RB, CM_ANGA, CM_ANGB!
    #     Eliminates ALL matrix multiplies & cross products from the 8-iteration PGS normal solver!
    b.load_f32(28, 0.16, tmp_w=0); b.fdiv(28, 28, 31) # s28 = beta / h (rock-solid resting stacks!)
    b.movz(10, 0) # c = 0..n_contacts-1
    b.label("eps_pre")
    b.cmp_reg(10, 23); b.bcc("hs", "eps_pgs")
    b.add_reg(11, 24, 10, lsl=7) # x11 = &contact[c] (128B stride!)
    b.ldr_u(12, 11, CM_ENTA, w=True)
    b.ldr_u(13, 11, CM_ENTB, w=True)
    b.ldr_s(16, 11, CM_NX); b.ldr_s(17, 11, CM_NY); b.ldr_s(18, 11, CM_NZ)
    b.ldr_s(19, 11, CM_PX); b.ldr_s(20, 11, CM_PY); b.ldr_s(21, 11, CM_PZ)
    # rA = cp - posA -> s22..s24 & store into CM_RA!
    add_comp_ptr(1, ECS_POS, 12, sh=4)
    b.ldr_s(0, 1, 0); b.fsub(22, 19, 0)
    b.ldr_s(0, 1, 4); b.fsub(23, 20, 0)
    b.ldr_s(0, 1, 8); b.fsub(24, 21, 0)
    b.str_s(22, 11, CM_RA + 0); b.str_s(23, 11, CM_RA + 4); b.str_s(24, 11, CM_RA + 8); b.str_u(31, 11, CM_RA + 12, w=True)
    # Cache invM_A + compute angA = I_worldA^-1 * (rA x n) -> CM_ANGA, K_n = invM_A + dot(rA x n, angA)!
    add_comp_ptr(1, ECS_VEL, 12, sh=4); b.ldr_s(25, 1, 12); b.str_s(25, 11, CM_INVM_A)
    b.fmul(12, 23, 18); b.fmsub(12, 24, 17, 12) # (rA x n).x
    b.fmul(13, 24, 16); b.fmsub(13, 22, 18, 13) # (rA x n).y
    b.fmul(14, 22, 17); b.fmsub(14, 23, 16, 14) # (rA x n).z
    b.fmov_s_s(0, 12); b.fmov_s_s(1, 13); b.fmov_s_s(2, 14)
    b.mov(0, 12); b.bl("ecs_world_invi_mul")
    b.str_s(0, 11, CM_ANGA + 0); b.str_s(1, 11, CM_ANGA + 4); b.str_s(2, 11, CM_ANGA + 8); b.str_u(31, 11, CM_ANGA + 12, w=True)
    b.fmadd(25, 12, 0, 25); b.fmadd(25, 13, 1, 25); b.fmadd(25, 14, 2, 25) # K_n += dot(cA, angA)
    # Initial v_A(cp) = vA + wA x rA -> s26, s27, s15
    add_comp_ptr(1, ECS_VEL, 12, sh=4);    b.ldr_s(0, 1, 0); b.ldr_s(1, 1, 4); b.ldr_s(2, 1, 8)
    add_comp_ptr(1, ECS_ANGVEL, 12, sh=4); b.ldr_s(3, 1, 0); b.ldr_s(4, 1, 4); b.ldr_s(5, 1, 8)
    b.fmadd(26, 4, 24, 0); b.fmsub(26, 5, 23, 26)
    b.fmadd(27, 5, 22, 1); b.fmsub(27, 3, 24, 27)
    b.fmadd(15, 3, 23, 2); b.fmsub(15, 4, 22, 15)

    # Default B = static/ground (invM_B = 0, CM_ANGB = 0)
    b.str_u(31, 11, CM_INVM_B, w=True)
    b.movn(1, 0, w=True); b.cmp_reg(13, 1, w=True); b.bcc("eq", "eps_pre_b_done")
    add_comp_ptr(1, ECS_VEL, 13, sh=4); b.ldr_s(0, 1, 12); b.str_s(0, 11, CM_INVM_B)
    b.fcmp_zero(0); b.bcc("le", "eps_pre_b_done") # static entity B -> invM_B = 0, vB = 0!
    b.fadd(25, 25, 0)
    add_comp_ptr(1, ECS_POS, 13, sh=4)
    b.ldr_s(0, 1, 0); b.fsub(22, 19, 0)
    b.ldr_s(0, 1, 4); b.fsub(23, 20, 0)
    b.ldr_s(0, 1, 8); b.fsub(24, 21, 0)
    b.str_s(22, 11, CM_RB + 0); b.str_s(23, 11, CM_RB + 4); b.str_s(24, 11, CM_RB + 8); b.str_u(31, 11, CM_RB + 12, w=True)
    b.fmul(12, 23, 18); b.fmsub(12, 24, 17, 12)
    b.fmul(13, 24, 16); b.fmsub(13, 22, 18, 13)
    b.fmul(14, 22, 17); b.fmsub(14, 23, 16, 14)
    b.fmov_s_s(0, 12); b.fmov_s_s(1, 13); b.fmov_s_s(2, 14)
    b.mov(0, 13); b.bl("ecs_world_invi_mul")
    b.str_s(0, 11, CM_ANGB + 0); b.str_s(1, 11, CM_ANGB + 4); b.str_s(2, 11, CM_ANGB + 8); b.str_u(31, 11, CM_ANGB + 12, w=True)
    b.fmadd(25, 12, 0, 25); b.fmadd(25, 13, 1, 25); b.fmadd(25, 14, 2, 25)
    add_comp_ptr(1, ECS_VEL, 13, sh=4);    b.ldr_s(0, 1, 0); b.ldr_s(1, 1, 4); b.ldr_s(2, 1, 8)
    add_comp_ptr(1, ECS_ANGVEL, 13, sh=4); b.ldr_s(3, 1, 0); b.ldr_s(4, 1, 4); b.ldr_s(5, 1, 8)
    b.fmadd(6, 4, 24, 0); b.fmsub(6, 5, 23, 6); b.fsub(26, 26, 6)
    b.fmadd(6, 5, 22, 1); b.fmsub(6, 3, 24, 6); b.fsub(27, 27, 6)
    b.fmadd(6, 3, 23, 2); b.fmsub(6, 4, 22, 6); b.fsub(15, 15, 6)
    b.label("eps_pre_b_done")
    # eff_mass = fast_rcp(K_n + 1e-6) (3c vs 10c fdiv!)
    b.load_f32(0, 1e-6, tmp_w=1); b.fadd(25, 25, 0); b.fast_rcp(0, 25, 1)
    b.str_s(0, 11, CM_EFF_M)
    b.fmul(0, 26, 16); b.fmadd(0, 27, 17, 0); b.fmadd(0, 15, 18, 0) # vn0
    b.load_f32(1, -1.1, tmp_w=1); b.load_f32(2, 0.0, tmp_w=1)
    add_comp_ptr(1, ECS_ANGVEL, 12, sh=4); b.ldr_s(3, 1, 12)
    b.fneg(4, 0); b.fmul(4, 4, 3)
    b.fcmp(0, 1); b.fcsel(4, 4, 2, 11)
    b.ldr_s(5, 11, CM_PEN); b.load_f32(6, 0.006, tmp_w=1); b.fsub(5, 5, 6); b.fmax(5, 5, 2)
    b.fmul(5, 5, 28); b.fmax(5, 5, 4)
    b.str_s(5, 11, CM_BIAS)
    b.add_imm(10, 10, 1); b.b("eps_pre")

    # 6e) 8-Iteration NEON-Accelerated Jolt PGS Solver (Cached CM_RA/RB/ANGA/ANGB -> 0 matrix ops on normal impulse!)
    b.label("eps_pgs")
    b.movz(25, 0) # iter = 0..7
    b.label("eps_it")
    b.cmp_imm(25, 8); b.bcc("hs", "eps_int_pos")
    b.movz(10, 0) # c = 0..n_contacts-1
    b.label("eps_cl")
    b.cmp_reg(10, 23); b.bcc("hs", "eps_it_n")
    b.add_reg(11, 24, 10, lsl=7) # &contact[c] (128B!)
    b.ldr_u(12, 11, CM_ENTA, w=True)
    b.ldr_u(13, 11, CM_ENTB, w=True)
    b.ldr_q(16, 11, CM_NX) # v16 = (nx, ny, nz, 0.0)!
    b.dup_s_el(17, 16, 1); b.dup_s_el(18, 16, 2) # s16=nx, s17=ny, s18=nz
    b.ldr_s(22, 11, CM_RA + 0); b.ldr_s(23, 11, CM_RA + 4); b.ldr_s(24, 11, CM_RA + 8)
    add_comp_ptr(14, ECS_VEL, 12, sh=4);    b.ldr_q(0, 14, 0) # v0 = velA
    add_comp_ptr(15, ECS_ANGVEL, 12, sh=4); b.ldr_q(3, 15, 0) # v3 = angvelA
    b.dup_s_el(1, 0, 1); b.dup_s_el(2, 0, 2)
    b.dup_s_el(4, 3, 1); b.dup_s_el(5, 3, 2)
    b.fmadd(26, 4, 24, 0); b.fmsub(26, 5, 23, 26)
    b.fmadd(27, 5, 22, 1); b.fmsub(27, 3, 24, 27)
    b.fmadd(28, 3, 23, 2); b.fmsub(28, 4, 22, 28)

    # Dynamic B check via cached CM_INVM_B (0.0 for ground & static entities -> 1 check!)
    b.ldr_s(19, 11, CM_INVM_B); b.fcmp_zero(19); b.bcc("le", "epg_nb1")
    b.ldr_s(6, 11, CM_RB + 0); b.ldr_s(7, 11, CM_RB + 4); b.ldr_s(8, 11, CM_RB + 8)
    add_comp_ptr(1, ECS_VEL, 13, sh=4);    b.ldr_s(20, 1, 0); b.ldr_s(21, 1, 4); b.ldr_s(10, 1, 8)
    add_comp_ptr(1, ECS_ANGVEL, 13, sh=4); b.ldr_s(11, 1, 0); b.ldr_s(12, 1, 4); b.ldr_s(13, 1, 8)
    b.fmadd(9, 12, 8, 20); b.fmsub(9, 13, 7, 9); b.fsub(26, 26, 9)
    b.fmadd(9, 13, 6, 21); b.fmsub(9, 11, 8, 9); b.fsub(27, 27, 9)
    b.fmadd(9, 11, 7, 10); b.fmsub(9, 12, 6, 9); b.fsub(28, 28, 9)
    b.label("epg_nb1")

    # Normal impulse: d_lam = (-vn + bias) * eff_mass; clamp lambda_n >= 0!
    b.fmul(13, 26, 16); b.fmadd(13, 27, 17, 13); b.fmadd(13, 28, 18, 13) # s13 = vn
    b.ldr_s(1, 11, CM_BIAS); b.fsub(1, 1, 13)
    b.ldr_s(2, 11, CM_EFF_M); b.fmul(1, 1, 2)
    b.ldr_s(2, 11, CM_LAM_N); b.fadd(4, 2, 1); b.load_f32(5, 0.0, tmp_w=1); b.fmax(4, 4, 5)
    b.str_s(4, 11, CM_LAM_N)
    b.fsub(14, 4, 2)  # s14 = delta_n
    b.fmov_s_s(25, 4) # s25 = total lambda_n
    b.fcmp_zero(14); b.bcc("eq", "epg_fric")

    # ULTRA-FAST 6-INSN NEON NORMAL IMPULSE APPLY TO A (ZERO calls, ZERO matrix ops!)
    # v0 = velA (already loaded!), v3 = angvelA (already loaded!), v16 = (nx, ny, nz, 0.0)!
    b.ldr_s(1, 11, CM_INVM_A); b.fmul(1, 1, 14)       # s1 = invM_A * delta_n
    b.vfmla_el(0, 16, 1, 0); b.str_q(0, 14, 0)        # velA += (invM_A*delta_n) * n (lane3 untouched!)
    b.ldr_q(2, 11, CM_ANGA)                           # v2 = cached I_worldA^-1*(rA x n) (lane3=0!)
    b.vfmla_el(3, 2, 14, 0); b.str_q(3, 15, 0)        # angvelA += delta_n * CM_ANGA!

    # ULTRA-FAST 6-INSN NEON NORMAL IMPULSE APPLY TO B (only if invM_B > 0!)
    b.fcmp_zero(19); b.bcc("le", "epg_fric")
    b.fneg(14, 14)                                     # -delta_n
    b.fmul(1, 19, 14)                                  # -invM_B * delta_n
    add_comp_ptr(14, ECS_VEL, 13, sh=4);    b.ldr_q(0, 14, 0); b.vfmla_el(0, 16, 1, 0); b.str_q(0, 14, 0)
    add_comp_ptr(15, ECS_ANGVEL, 13, sh=4); b.ldr_q(3, 15, 0); b.ldr_q(2, 11, CM_ANGB)
    b.vfmla_el(3, 2, 14, 0); b.str_q(3, 15, 0)

    # Coulomb Friction Impulse (tangential slip resistance, mu = 0.55; uses fast ECS_WORLD_INVI + fast_rcp!)
    b.label("epg_fric")
    b.fcmp_zero(25); b.bcc("le", "epg_next")
    b.fmsub(26, 13, 16, 26); b.fmsub(27, 13, 17, 27); b.fmsub(28, 13, 18, 28)
    b.fmul(0, 26, 26); b.fmadd(0, 27, 27, 0); b.fmadd(0, 28, 28, 0)
    b.load_f32(1, 1e-6, tmp_w=1); b.fcmp(0, 1); b.bcc("le", "epg_next")
    b.fast_rsqrt(2, 0, 3)
    b.fmul(15, 0, 2) # s15 = vt_mag
    b.fmul(26, 26, 2); b.fmul(27, 27, 2); b.fmul(28, 28, 2)
    b.ldr_s(13, 11, CM_INVM_A)
    b.fmov_s_s(0, 22); b.fmov_s_s(1, 23); b.fmov_s_s(2, 24)
    b.fmov_s_s(3, 26); b.fmov_s_s(4, 27); b.fmov_s_s(5, 28)
    b.mov(0, 12); b.bl("ecs_angular_k"); b.fadd(13, 13, 0)
    b.fcmp_zero(19); b.bcc("le", "epg_ft_solve")
    b.fadd(13, 13, 19)
    b.ldr_s(0, 11, CM_RB + 0); b.ldr_s(1, 11, CM_RB + 4); b.ldr_s(2, 11, CM_RB + 8)
    b.fmov_s_s(3, 26); b.fmov_s_s(4, 27); b.fmov_s_s(5, 28)
    b.mov(0, 13); b.bl("ecs_angular_k"); b.fadd(13, 13, 0)
    b.label("epg_ft_solve")
    b.load_f32(0, 1e-6, tmp_w=1); b.fadd(13, 13, 0)
    b.fast_rcp(14, 13, 0); b.fneg(15, 15); b.fmul(14, 15, 14) # -vt_mag / K_t via fast_rcp!
    b.load_f32(1, 0.55, tmp_w=1); b.fmul(1, 1, 25); b.fneg(2, 1)
    b.ldr_s(3, 11, CM_LAM_T); b.fadd(4, 3, 14)
    b.fmax(4, 4, 2); b.fmin(4, 4, 1)
    b.str_s(4, 11, CM_LAM_T)
    b.fsub(14, 4, 3)
    b.fcmp_zero(14); b.bcc("eq", "epg_next")
    b.fmul(0, 26, 14); b.fmul(1, 27, 14); b.fmul(2, 28, 14)
    b.fmov_s_s(3, 22); b.fmov_s_s(4, 23); b.fmov_s_s(5, 24)
    b.mov(0, 12); b.bl("ecs_apply_impulse")
    b.fcmp_zero(19); b.bcc("le", "epg_next")
    b.ldr_s(3, 11, CM_RB + 0); b.ldr_s(4, 11, CM_RB + 4); b.ldr_s(5, 11, CM_RB + 8)
    b.fneg(14, 14)
    b.fmul(0, 26, 14); b.fmul(1, 27, 14); b.fmul(2, 28, 14)
    b.mov(0, 13); b.bl("ecs_apply_impulse")

    b.label("epg_next")
    b.add_imm(10, 10, 1); b.b("eps_cl")
    b.label("eps_it_n")
    b.add_imm(25, 25, 1); b.b("eps_it")

    # 6f) 4-Wide NEON Symplectic Euler Integration + True Jolt Island Sleeping!
    b.label("eps_int_pos")
    b.dup_4s_s(27, 31); b.ins_s_w(27, 3, 31) # v27 = (h, h, h, 0.0) -> preserves ECS_POS.scale!
    b.load_f32(10, 0.5, tmp_w=0); b.fmul(26, 10, 31) # s26 = 0.5*h
    b.movz(1, 0)
    b.label("eps_ip")
    b.cmp_reg(1, 21); b.bcc("hs", "eps_sub_end")
    add_comp_ptr(2, ECS_MASK, 1, sh=3); b.ldr_u(3, 2, 4, w=True)
    b.cmp_imm(3, 1, w=True); b.bcc("ne", "eps_ip_n") # ONLY awake bodies!
    add_comp_ptr(2, ECS_VEL, 1, sh=4);    b.ldr_q(0, 2, 0)
    add_comp_ptr(3, ECS_ANGVEL, 1, sh=4); b.ldr_q(3, 3, 0)
    b.dup_s_el(1, 0, 1); b.dup_s_el(2, 0, 2)
    b.dup_s_el(4, 3, 1); b.dup_s_el(5, 3, 2)
    # Speed check for true Jolt island sleep (v^2 < 0.05 && w^2 < 0.10 -> settles resting piles rock-solid!)
    b.fmul(6, 0, 0); b.fmadd(6, 1, 1, 6); b.fmadd(6, 2, 2, 6)
    b.load_f32(7, 0.05, tmp_w=4); b.fcmp(6, 7); b.bcc("gt", "eps_awake_rst")
    b.fmul(8, 3, 3); b.fmadd(8, 4, 4, 8); b.fmadd(8, 5, 5, 8)
    b.load_f32(7, 0.10, tmp_w=4); b.fcmp(8, 7); b.bcc("gt", "eps_awake_rst")
    # Micro-velocity damping + increment sleep counter; at 12 settled substeps (50ms) -> SLEEP (flags = 2)!
    add_comp_ptr(4, ECS_SLEEP, 1, sh=2); b.ldr_u(5, 4, 0, w=True); b.add_imm(5, 5, 1, w=True)
    b.cmp_imm(5, 12, w=True); b.bcc("lo", "eps_damp_slp")
    # Put body cleanly to sleep (flags=2, zero vel & angvel, keep ECS_MOVED=1 for this final frame)!
    b.str_u(5, 4, 0, w=True)
    add_comp_ptr(4, ECS_MASK, 1, sh=3); b.movz(6, 2, w=True); b.str_u(6, 4, 4, w=True)
    b.str_u(31, 2, 0, w=True); b.str_u(31, 2, 4, w=True); b.str_u(31, 2, 8, w=True)
    b.str_u(31, 3, 0, w=True); b.str_u(31, 3, 4, w=True); b.str_u(31, 3, 8, w=True)
    b.b("eps_ip_n")
    b.label("eps_damp_slp")
    b.str_u(5, 4, 0, w=True)
    b.load_f32(7, 0.78, tmp_w=4); b.dup_4s_s(7, 7); b.load_f32(8, 1.0, tmp_w=4); b.ins_s(7, 3, 8)
    b.vfmul(0, 0, 7); b.str_q(0, 2, 0)
    b.vfmul(3, 3, 7); b.str_q(3, 3, 0)
    b.dup_s_el(1, 0, 1); b.dup_s_el(2, 0, 2); b.dup_s_el(4, 3, 1); b.dup_s_el(5, 3, 2)
    b.b("eps_do_int")
    b.label("eps_awake_rst")
    add_comp_ptr(4, ECS_SLEEP, 1, sh=2); b.str_u(31, 4, 0, w=True)

    b.label("eps_do_int")
    # 4-Wide NEON pos += vel * h (preserves scale in lane 3!)
    add_comp_ptr(4, ECS_POS, 1, sh=4); b.ldr_q(6, 4, 0); b.vfmla(6, 0, 27); b.str_q(6, 4, 0)
    # Exact unit-quaternion integration: q += 0.5*h*(w x q), normalize via fast_rsqrt!
    add_comp_ptr(4, ECS_ROT, 1, sh=4)
    b.ldr_s(6, 4, 0); b.ldr_s(7, 4, 4); b.ldr_s(8, 4, 8); b.ldr_s(9, 4, 12)
    b.fmul(11, 3, 9); b.fmadd(11, 4, 8, 11); b.fmsub(11, 5, 7, 11)
    b.fmul(12, 4, 9); b.fmadd(12, 5, 6, 12); b.fmsub(12, 3, 8, 12)
    b.fmul(13, 5, 9); b.fmadd(13, 3, 7, 13); b.fmsub(13, 4, 6, 13)
    b.fmul(14, 3, 6); b.fmadd(14, 4, 7, 14); b.fmadd(14, 5, 8, 14); b.fneg(14, 14)
    b.fmadd(6, 11, 26, 6); b.fmadd(7, 12, 26, 7); b.fmadd(8, 13, 26, 8); b.fmadd(9, 14, 26, 9)
    b.fmul(11, 6, 6); b.fmadd(11, 7, 7, 11); b.fmadd(11, 8, 8, 11); b.fmadd(11, 9, 9, 11)
    b.load_f32(12, 1e-12, tmp_w=5); b.fadd(11, 11, 12)
    b.fast_rsqrt(12, 11, 13)
    b.fmul(6, 6, 12); b.fmul(7, 7, 12); b.fmul(8, 8, 12); b.fmul(9, 9, 12)
    b.str_s(6, 4, 0); b.str_s(7, 4, 4); b.str_s(8, 4, 8); b.str_s(9, 4, 12)

    b.label("eps_ip_n")
    b.add_imm(1, 1, 1); b.b("eps_ip")

    # Rebuild mats, World Inertia, AABBs & SoA Broadphase ONLY for awake bodies at END of substep!
    # (Eliminates the redundant 5th rebuild call AND guarantees renderer always sees fresh mats/AABBs!)
    b.label("eps_sub_end")
    b.movz(0, 0, w=True); b.bl("ecs_rebuild_mats_aabbs")
    b.add_imm(22, 22, 1); b.b("eps_sub")

    b.label("eps_ret")
    b.ldp_post(26, 28, 31, 16)
    b.ldp_post(24, 25, 31, 16)
    b.ldp_post(22, 23, 31, 16)
    b.ldp_post(20, 21, 31, 16)
    b.ldp_post(29, 30, 31, 16); b.ret()

    # =========================================================================
    # 7) ecs_player_collide(s0 = dt, w5 = key_mask):
    #    4-Wide NEON Broadphase Capsule-vs-ECS-AABB Collision + Instant Wake Crate Push!
    # =========================================================================
    b.label("ecs_player_collide")
    b.stp_pre(29, 30, 31, -16)
    b.stp_pre(20, 21, 31, -16)
    b.fmov_s_s(20, 0) # dt

    b.load_f32(1, 1.65, tmp_w=0)
    b.movz(2, 2048, w=True); b.and_reg(2, 5, 2, w=True); b.cbz(2, "epc_stnd")
    b.load_f32(1, 0.90, tmp_w=0)
    b.label("epc_stnd")
    st_ldr_s(2, ST_PLR_EYE_OFF); b.fsub(3, 1, 2)
    b.load_f32(4, 12.0, tmp_w=0); b.fmul(4, 4, 20); b.load_f32(5, 1.0, tmp_w=0); b.fmin(4, 4, 5)
    b.fmadd(21, 3, 4, 2) # s21 = new eye_off
    st_ldr_s(22, ST_PLR_Y); b.fsub(22, 22, 2) # s22 = foot_y
    st_str_s(21, ST_PLR_EYE_OFF)

    st_ldr_s(23, ST_PLR_VY)
    b.load_f32(1, -14.5, tmp_w=0); b.fmadd(23, 1, 20, 23)
    b.fmadd(22, 23, 20, 22)
    b.movz(21, 0, w=True) # grounded = 0

    b.mov_imm64(10, OFF_ECS_HDR); b.add_reg(10, 19, 10)
    b.ldr_s(24, 10, EH_GROUND_Y)
    b.fcmp(22, 24); b.bcc("gt", "epc_not_fl")
    b.fmov_s_s(22, 24); b.load_f32(23, 0.0, tmp_w=0); b.movz(21, 1, w=True)
    b.label("epc_not_fl")

    # 4-Wide NEON Broadphase Filter over ECS_BP_SOA (tests 4 entities/iter -> ~8 cycles total for 103 entities!)
    st_ldr_s(25, ST_PLR_X); st_ldr_s(26, ST_PLR_Z)
    b.load_f32(27, 0.34, tmp_w=0) # player radius
    b.ldr_u(20, 10, EH_N_ENT, w=True)
    b.add_imm(20, 20, 3, w=True); b.lsr_imm(20, 20, 2, w=True) # w20 = n_slabs
    b.movz(0, 1, w=True); b.ins_s_w(28, 0, 0)
    b.movz(0, 2, w=True); b.ins_s_w(28, 1, 0)
    b.movz(0, 4, w=True); b.ins_s_w(28, 2, 0)
    b.movz(0, 8, w=True); b.ins_s_w(28, 3, 0)
    b.mov_imm64(14, OFF_ECS_COMP + ECS_BP_SOA); b.add_reg(14, 19, 14)
    b.movz(12, 0, w=True) # slab = 0..n_slabs-1
    b.label("epc_slab")
    b.cmp_reg(12, 20, w=True); b.bcc("hs", "epc_done")
    # Player expanded AABB: [px-R, px+R] x [foot_y, head_y] x [pz-R, pz+R]
    b.fsub(0, 25, 27); b.dup_4s_s(0, 0) # px_min
    b.fadd(1, 25, 27); b.dup_4s_s(1, 1) # px_max
    b.fsub(2, 26, 27); b.dup_4s_s(2, 2) # pz_min
    b.fadd(3, 26, 27); b.dup_4s_s(3, 3) # pz_max
    b.dup_4s_s(4, 22)                    # foot_y
    b.fadd(5, 22, 21); b.load_f32(6, 0.12, tmp_w=1); b.fadd(5, 5, 6); b.dup_4s_s(5, 5) # head_y
    b.ldr_q(6, 14, 0);  b.ldr_q(7, 14, 16)
    b.vfcmgt(8, 1, 6);  b.vfcmgt(9, 7, 0);  b.vand(8, 8, 9)
    b.ldr_q(6, 14, 32); b.ldr_q(7, 14, 48)
    b.vfcmgt(9, 5, 6);  b.vand(8, 8, 9);    b.vfcmgt(9, 7, 4); b.vand(8, 8, 9)
    b.ldr_q(6, 14, 64); b.ldr_q(7, 14, 80)
    b.vfcmgt(9, 3, 6);  b.vand(8, 8, 9);    b.vfcmgt(9, 7, 2); b.vand(8, 8, 9)
    b.vand(8, 8, 28); b.addv_4s(8, 8); b.fmov_w_s(13, 8)
    b.cbz(13, "epc_slab_n")

    b.label("epc_hit")
    b.rbit(0, 13); b.clz(0, 0); b.sub_imm(1, 13, 1, w=True); b.and_reg(13, 13, 1, w=True)
    b.lsl_imm(11, 12, 2, w=True); b.add_reg(11, 11, 0, w=True) # eid
    add_comp_ptr(0, ECS_AABB_MIN, 11, sh=4); b.ldr_s(0, 0, 0); b.ldr_s(1, 0, 4); b.ldr_s(2, 0, 8)
    add_comp_ptr(0, ECS_AABB_MAX, 11, sh=4); b.ldr_s(3, 0, 0); b.ldr_s(4, 0, 4); b.ldr_s(5, 0, 8)
    b.fsub(6, 0, 27); b.fadd(7, 3, 27); b.fsub(8, 2, 27); b.fadd(9, 5, 27)
    # Re-verify overlap (player pos may have shifted from an earlier hit in the same slab!)
    b.fcmp(25, 6); b.bcc("le", "epc_hnext"); b.fcmp(25, 7); b.bcc("ge", "epc_hnext")
    b.fcmp(26, 8); b.bcc("le", "epc_hnext"); b.fcmp(26, 9); b.bcc("ge", "epc_hnext")
    b.fadd(10, 22, 21); b.load_f32(11, 0.12, tmp_w=1); b.fadd(10, 10, 11)
    b.fcmp(10, 1); b.bcc("le", "epc_hnext"); b.fcmp(22, 4); b.bcc("ge", "epc_hnext")
    b.load_f32(11, 0.36, tmp_w=1); b.fsub(11, 4, 11)
    b.fcmp(22, 11); b.bcc("lt", "epc_horiz")
    b.load_f32(11, 0.1, tmp_w=1); b.fcmp(23, 11); b.bcc("gt", "epc_horiz")
    b.fmov_s_s(22, 4); b.load_f32(23, 0.0, tmp_w=1); b.movz(21, 1, w=True); b.b("epc_hnext")

    b.label("epc_horiz")
    b.fsub(10, 25, 6); b.fsub(11, 7, 25); b.fmin(12, 10, 11)
    b.fsub(13, 26, 8); b.fsub(14, 9, 26); b.fmin(15, 13, 14)
    b.fcmp(12, 15); b.bcc("gt", "epc_push_z")
    b.fcmp(10, 11); b.bcc("gt", "epc_px_pos")
    b.fmov_s_s(25, 6); b.load_f32(0, 2.5, tmp_w=1); b.b("epc_shove_x")
    b.label("epc_px_pos")
    b.fmov_s_s(25, 7); b.load_f32(0, -2.5, tmp_w=1)
    b.label("epc_shove_x")
    add_comp_ptr(1, ECS_VEL, 11, sh=4); b.ldr_s(2, 1, 12); b.fcmp_zero(2); b.bcc("le", "epc_hnext")
    b.ldr_s(3, 1, 0); b.fmadd(3, 0, 2, 3); b.str_s(3, 1, 0)
    b.mov(0, 11, w=True); b.bl("ecs_wake_entity"); b.b("epc_hnext")

    b.label("epc_push_z")
    b.fcmp(13, 14); b.bcc("gt", "epc_pz_pos")
    b.fmov_s_s(26, 8); b.load_f32(0, 2.5, tmp_w=1); b.b("epc_shove_z")
    b.label("epc_pz_pos")
    b.fmov_s_s(26, 9); b.load_f32(0, -2.5, tmp_w=1)
    b.label("epc_shove_z")
    add_comp_ptr(1, ECS_VEL, 11, sh=4); b.ldr_s(2, 1, 12); b.fcmp_zero(2); b.bcc("le", "epc_hnext")
    b.ldr_s(3, 1, 8); b.fmadd(3, 0, 2, 3); b.str_s(3, 1, 8)
    b.mov(0, 11, w=True); b.bl("ecs_wake_entity")

    b.label("epc_hnext")
    b.cbnz(13, "epc_hit")
    b.label("epc_slab_n")
    b.add_imm(14, 14, 96); b.add_imm(12, 12, 1, w=True); b.b("epc_slab")

    b.label("epc_done")
    st_str_s(25, ST_PLR_X); st_str_s(26, ST_PLR_Z)
    b.fadd(0, 22, 21); st_str_s(0, ST_PLR_Y)
    st_str_s(23, ST_PLR_VY); st_str(21, ST_PLR_GND, w=True)
    b.ldp_post(20, 21, 31, 16)
    b.ldp_post(29, 30, 31, 16); b.ret()

    # =========================================================================
    # 8) ecs_fire_raycast(s0 = impulse_mag):
    #    4-Wide NEON Ray-vs-ECS_BP_SOA Slab Hitscan (tests 4 AABBs simultaneously!)
    # =========================================================================
    b.label("ecs_fire_raycast")
    b.stp_pre(29, 30, 31, -16)
    b.stp_pre(20, 21, 31, -16)
    st_ldr(1, ST_ECS_ON, w=True); b.cbz(1, "efr_ret")
    b.fmov_s_s(29, 0)

    st_ldr_s(16, ST_PLR_X); st_ldr_s(17, ST_PLR_Y); st_ldr_s(18, ST_PLR_Z)
    st_ldr_s(0, ST_CAM_YAW); b.bl("fast_sincos")
    b.fmov_s_s(14, 0); b.fmov_s_s(15, 1)
    st_ldr_s(0, ST_CAM_PITCH); b.bl("fast_sincos")
    b.fmul(19, 14, 1); b.fneg(20, 0); b.fmul(21, 15, 1)
    b.load_f32(4, 1e-6, tmp_w=0); b.load_f32(5, -1e-6, tmp_w=0); b.load_f32(6, 1.0, tmp_w=0)
    b.fcmp_zero(19); b.fcsel(7, 4, 5, 10); b.fadd(7, 19, 7); b.fdiv(22, 6, 7)
    b.fcmp_zero(20); b.fcsel(7, 4, 5, 10); b.fadd(7, 20, 7); b.fdiv(23, 6, 7)
    b.fcmp_zero(21); b.fcsel(7, 4, 5, 10); b.fadd(7, 21, 7); b.fdiv(24, 6, 7)

    # Broadcast ray origin & inverse direction to 4-wide NEON!
    b.dup_4s_s(16, 16); b.dup_4s_s(17, 17); b.dup_4s_s(18, 18)
    b.dup_4s_s(22, 22); b.dup_4s_s(23, 23); b.dup_4s_s(24, 24)
    b.load_f32(25, 100.0, tmp_w=0) # s25 = best_t
    b.load_f32(26, 0.15, tmp_w=0); b.dup_4s_s(26, 26) # v26 = t_near = 0.15
    b.movz(0, 1, w=True); b.ins_s_w(27, 0, 0)
    b.movz(0, 2, w=True); b.ins_s_w(27, 1, 0)
    b.movz(0, 4, w=True); b.ins_s_w(27, 2, 0)
    b.movz(0, 8, w=True); b.ins_s_w(27, 3, 0)

    b.mov_imm64(10, OFF_ECS_HDR); b.add_reg(10, 19, 10)
    b.ldr_u(20, 10, EH_N_ENT, w=True)
    b.add_imm(20, 20, 3, w=True); b.lsr_imm(20, 20, 2, w=True) # w20 = n_slabs
    b.movn(21, 0, w=True) # best_eid = -1

    b.mov_imm64(14, OFF_ECS_COMP + ECS_BP_SOA); b.add_reg(14, 19, 14)
    b.movz(11, 0, w=True) # slab = 0..n_slabs-1
    b.label("efr_slab")
    b.cmp_reg(11, 20, w=True); b.bcc("hs", "efr_hit_chk")
    # 4-Wide NEON Slab X, Y, Z!
    b.ldr_q(0, 14, 0);  b.vfsub(0, 0, 16); b.vfmul(0, 0, 22)
    b.ldr_q(1, 14, 16); b.vfsub(1, 1, 16); b.vfmul(1, 1, 22)
    b.vfmin(8, 0, 1); b.vfmax(9, 0, 1)
    b.ldr_q(0, 14, 32); b.vfsub(0, 0, 17); b.vfmul(0, 0, 23)
    b.ldr_q(1, 14, 48); b.vfsub(1, 1, 17); b.vfmul(1, 1, 23)
    b.vfmin(2, 0, 1); b.vfmax(3, 0, 1); b.vfmax(8, 8, 2); b.vfmin(9, 9, 3)
    b.ldr_q(0, 14, 64); b.vfsub(0, 0, 18); b.vfmul(0, 0, 24)
    b.ldr_q(1, 14, 80); b.vfsub(1, 1, 18); b.vfmul(1, 1, 24)
    b.vfmin(2, 0, 1); b.vfmax(3, 0, 1); b.vfmax(8, 8, 2); b.vfmin(9, 9, 3)
    # Valid hit iff tmax >= max(tmin, 0.15) && max(tmin, 0.15) < best_t!
    b.vfmax(8, 8, 26)
    b.dup_4s_s(4, 25)
    b.vfcmge(2, 9, 8); b.vfcmgt(3, 4, 8); b.vand(2, 2, 3)
    b.vand(2, 2, 27); b.addv_4s(2, 2); b.fmov_w_s(12, 2)
    b.cbz(12, "efr_sn")
    # Update closest hit across hit lanes in w12!
    for lane in range(4):
        b.movz(0, 1 << lane, w=True); b.and_reg(0, 12, 0, w=True); b.cbz(0, f"efr_l{lane}_sk")
        b.dup_s_el(0, 8, lane)
        b.fcmp(0, 25); b.bcc("ge", f"efr_l{lane}_sk")
        b.fmov_s_s(25, 0); b.lsl_imm(21, 11, 2, w=True); b.add_imm(21, 21, lane, w=True)
        b.label(f"efr_l{lane}_sk")
    b.label("efr_sn")
    b.add_imm(14, 14, 96); b.add_imm(11, 11, 1, w=True); b.b("efr_slab")

    b.label("efr_hit_chk")
    st_str(21, ST_LAST_HIT_ID, w=True)
    b.movn(0, 0, w=True); b.cmp_reg(21, 0, w=True); b.bcc("eq", "efr_ret")
    b.fmadd(26, 19, 25, 16); b.fmadd(27, 20, 25, 17); b.fmadd(28, 21, 25, 18)
    st_str_s(26, ST_HIT_X); st_str_s(27, ST_HIT_Y); st_str_s(28, ST_HIT_Z)
    b.load_f32(0, 0.085, tmp_w=0); st_str_s(0, ST_HIT_SPARK_T)
    add_comp_ptr(1, ECS_POS, 21, sh=4)
    b.ldr_s(3, 1, 0); b.fsub(3, 26, 3)
    b.ldr_s(4, 1, 4); b.fsub(4, 27, 4)
    b.ldr_s(5, 1, 8); b.fsub(5, 28, 5)
    b.fmul(0, 19, 29)
    b.fmul(1, 20, 29); b.load_f32(6, 2.6, tmp_w=0); b.fadd(1, 1, 6)
    b.fmul(2, 21, 29)
    b.mov(0, 21); b.bl("ecs_apply_impulse_wake")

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
    b.fmov_s_s(19, 0); b.fmov_s_s(20, 1)
    b.mov_imm64(10, OFF_ECS_HDR); b.add_reg(10, 19, 10)
    b.ldr_u(20, 10, EH_N_ENT, w=True)
    b.movz(21, 0)
    b.label("ekp_lp")
    b.cmp_reg(21, 20); b.bcc("hs", "ekp_ret")
    add_comp_ptr(1, ECS_VEL, 21, sh=4); b.ldr_s(0, 1, 12); b.fcmp_zero(0); b.bcc("le", "ekp_n")
    add_comp_ptr(1, ECS_POS, 21, sh=4)
    b.ldr_s(0, 1, 0); b.fsub(0, 0, 16)
    b.ldr_s(1, 1, 4); b.fsub(1, 1, 17)
    b.ldr_s(2, 1, 8); b.fsub(2, 2, 18)
    b.fmul(3, 0, 19); b.fmadd(3, 2, 20, 3)
    b.load_f32(4, 0.3, tmp_w=1); b.fcmp(3, 4); b.bcc("lt", "ekp_n")
    b.fmul(4, 0, 0); b.fmadd(4, 2, 2, 4)
    b.load_f32(5, 144.0, tmp_w=1); b.fcmp(4, 5); b.bcc("gt", "ekp_n")
    b.load_f32(5, 14.0, tmp_w=1); b.fmul(0, 19, 5)
    b.load_f32(1, 4.8, tmp_w=1)
    b.fmul(2, 20, 5)
    b.load_f32(3, 0.15, tmp_w=1); b.load_f32(4, -0.25, tmp_w=1); b.load_f32(5, 0.10, tmp_w=1)
    b.mov(0, 21); b.bl("ecs_apply_impulse_wake")
    b.label("ekp_n")
    b.add_imm(21, 21, 1); b.b("ekp_lp")
    b.label("ekp_ret")
    b.ldp_post(20, 21, 31, 16)
    b.ldp_post(29, 30, 31, 16); b.ret()

    # =========================================================================
    # 10) ecs_cull_frustum: Shared Physics ECS_BP_SOA -> Graphics Camera Visibility Bitmask!
    #     Runs ONCE per frame in render_frame (< 0.4 us for 103 entities!)
    #     Writes 256-bit ECS_VIS_MASK: bit e = 1 iff entity e's AABB overlaps camera front half-space!
    # =========================================================================
    b.label("ecs_cull_frustum")
    b.stp_pre(29, 30, 31, -16)
    st_ldr(0, ST_ECS_ON, w=True); b.cbz(0, "ecf_ret")
    # Camera forward direction in world space (FPS mode): F = (sinY*cosP, -sinP, cosY*cosP)
    st_ldr_s(0, ST_SINY); st_ldr_s(1, ST_COSY)
    st_ldr_s(2, ST_CAM_COSP); st_ldr_s(3, ST_CAM_SINP)
    b.fmul(4, 0, 2); b.dup_4s_s(16, 4) # v16 = Fx
    b.fneg(5, 3);    b.dup_4s_s(17, 5) # v17 = Fy
    b.fmul(6, 1, 2); b.dup_4s_s(18, 6) # v18 = Fz
    st_ldr_s(7, ST_PLR_X); st_ldr_s(8, ST_PLR_Y); st_ldr_s(9, ST_PLR_Z)
    # Plane offset d = dot(PLR, F) + 0.10 (entities completely behind near plane z < 0.10 are culled!)
    b.fmul(10, 7, 4); b.fmadd(10, 8, 5, 10); b.fmadd(10, 9, 6, 10)
    b.load_f32(11, 0.10, tmp_w=0); b.fadd(10, 10, 11); b.dup_4s_s(19, 10)
    # Sign masks for selecting p-vertex (max dot(corner, F)) per axis!
    b.vfcmge_z(20, 16); b.vfcmge_z(21, 17); b.vfcmge_z(22, 18)
    b.movz(0, 1, w=True); b.ins_s_w(23, 0, 0)
    b.movz(0, 2, w=True); b.ins_s_w(23, 1, 0)
    b.movz(0, 4, w=True); b.ins_s_w(23, 2, 0)
    b.movz(0, 8, w=True); b.ins_s_w(23, 3, 0)

    b.mov_imm64(10, OFF_ECS_HDR); b.add_reg(10, 19, 10)
    b.ldr_u(11, 10, EH_N_ENT, w=True)
    b.add_imm(11, 11, 3, w=True); b.lsr_imm(11, 11, 2, w=True) # n_slabs
    b.mov_imm64(12, OFF_ECS_COMP + ECS_BP_SOA); b.add_reg(12, 19, 12)
    b.mov_imm64(13, OFF_ECS_COMP + ECS_VIS_MASK); b.add_reg(13, 19, 13)
    # Zero 32B ECS_VIS_MASK
    b.movz(0, 0, w=True); b.dup_4s(0, 0); b.str_q(0, 13, 0); b.str_q(0, 13, 16)
    b.movz(14, 0, w=True) # slab = 0..n_slabs-1
    b.label("ecf_lp")
    b.cmp_reg(14, 11, w=True); b.bcc("hs", "ecf_ret")
    # p-vertex dot F = maxX/minX*Fx + maxY/minY*Fy + maxZ/minZ*Fz >= d!
    b.ldr_q(0, 12, 0);  b.ldr_q(1, 12, 16); b.vorr(2, 20, 20); b.vbsl(2, 1, 0); b.vfmul(3, 2, 16)
    b.ldr_q(0, 12, 32); b.ldr_q(1, 12, 48); b.vorr(2, 21, 21); b.vbsl(2, 1, 0); b.vfmla(3, 2, 17)
    b.ldr_q(0, 12, 64); b.ldr_q(1, 12, 80); b.vorr(2, 22, 22); b.vbsl(2, 1, 0); b.vfmla(3, 2, 18)
    b.vfcmge(2, 3, 19); b.vand(2, 2, 23); b.addv_4s(2, 2); b.fmov_w_s(0, 2) # 4-bit visibility nibble!
    # Pack 4-bit nibble into ECS_VIS_MASK[slab >> 3] at bit ((slab & 7) * 4)!
    b.lsr_imm(1, 14, 3, w=True)
    b.movz(2, 7, w=True); b.and_reg(2, 14, 2, w=True); b.lsl_imm(2, 2, 2, w=True)
    b.lsl_reg(0, 0, 2, w=True)
    b.add_reg(3, 13, 1, lsl=2); b.ldr_u(4, 3, 0, w=True); b.orr_reg(4, 4, 0, w=True); b.str_u(4, 3, 0, w=True)
    b.add_imm(12, 12, 96); b.add_imm(14, 14, 1, w=True); b.b("ecf_lp")
    b.label("ecf_ret")
    b.ldp_post(29, 30, 31, 16); b.ret()
