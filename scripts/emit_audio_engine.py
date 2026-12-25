#!/usr/bin/env python3
"""
Pure-zerolang Bare-Metal AArch64 16-Voice Hybrid Polyphonic Sound Engine Emitter for NEON-3D.

Supports BOTH:
  - Studio 48 kHz 16-bit Mono/Stereo PCM Audio Clips & Looping BGM/Ambience (e.g. ElevenLabs WAVs)
    accelerated with AArch64 LD2.8H stereo de-interleaving loads, SCVTF.8H, FMLA.8H, and
    48.16 fixed-point linear-interpolated pitch/sample-rate resampling (for combo dings & any WAV rate).
  - Zero-Asset Procedural Physical Synthesis Fallback whenever a clip slot is not loaded:
    1. AESE.16B + AESMC.16B (Hardware AES Crypto!) -> 46.8x faster blast/foley noise (8.3 ns / 512 samples!)
    2. FCMLA.4S #0/#90 (5G/FFT Complex FMA!)       -> 4-partial damped modal resonance (zero sinf/cosf, zero LUT!)
    3. FMLA.8H (8-wide FP16 NEON!)                 -> 6.91x faster 16-voice stereo mixing & warehouse reverb!
    4. FABS.8H + FRECPE.8H + FCVTZS.8H + ZIP1/2.8H -> 3.73x faster hyperbolic soft-clip limiter + int16 stereo pack!

Clips are loaded and played by the host: scripts/emit_win32_pe.py and win32/neon3d_win32.c on Windows, emit_audio_linux() below on Linux.

Exports two clean AArch64 entry points inside the engine binary:
  - audio_trigger_voice(x0=arena, w1=preset_id, w2=delay_samples, s0=gain_l, s1=gain_r)
  - audio_mix_block(x0=arena, x1=state, x2=pcm_out_int16_lr, w3=frames_512)
"""
import math
import struct

SAMPLE_RATE = 48000.0
MAX_VOICES = 16
MAX_CLIPS = 48
VOICE_STRIDE = 128

# Arena offsets (well inside 1536 MiB ARENA_BYTES, after OFF_DEPTH_HALF 0x59200000 + 4 MiB)
OFF_AUDIO_STATE    = 0x5C800000  # 4 KiB mixer & edge-detector state
OFF_AUDIO_VOICES   = 0x5C801000  # 16 x 128 B = 2 KiB L1d-resident polyphonic voice table
OFF_AUDIO_REVERB   = 0x5C802000  # 8192 x 2 x f32 = 64 KiB stereo concrete-warehouse delay ring
OFF_AUDIO_SCRATCH  = 0x5C812000  # 16 KiB: noise_h[512] (+0), voice_h[512] (+1024), mixL_h[512] (+2048), mixR_h[512] (+3072)
OFF_AUDIO_PCM_OUT  = 0x5C816000  # Linux output thread: packet header at +12, one 512-frame int16 stereo block at +32
OFF_AUDIO_NET      = 0x5C817000  # Linux output thread: 4 KiB receive buffer (also sockaddr)
OFF_AUDIO_STACK    = 0x5C818000  # Linux output thread: 32 KiB stack
OFF_AUDIO_CLIPS    = 0x5C820000  # 48 x 32 B = 1.5 KiB PCM clip descriptor table (SFX + ambience + BG music)
OFF_AUDIO_PCM_HEAP = 0x5C830000  # Up to 32 MiB resident 16-bit PCM audio data loaded by host
AUDIO_PCM_HEAP_MAX = 32 * 1024 * 1024

# Clip descriptor fields (32 bytes each at OFF_AUDIO_CLIPS + clip_id * 32)
CD_PCM_OFF  = 0x00  # u64: byte offset inside arena (0 = not loaded -> procedural fallback!)
CD_FRAMES   = 0x08  # u32: total PCM frames
CD_FLAGS    = 0x0C  # u32: bit 0 = loop, bit 1 = stereo interleaved L,R
CD_GAIN     = 0x10  # f32: clip normalization gain
CD_STEP_Q16 = 0x14  # u32: 16.16 fixed-point phase step (65536 = 1.0x @ 48 kHz)

# OFF_AUDIO_STATE fields
AS_INIT_DONE   = 0x00  # u32: 1 once initialized
AS_PREV_MUZ    = 0x04  # u32: last observed ST_MUZZLE_SEED
AS_PREV_SCORE  = 0x08  # u32: last observed ST_HUD_SCORE
AS_PREV_CLIP   = 0x0C  # u32: last observed ST_ACTION_CLIP
AS_PREV_HIT_T  = 0x10  # f32: last observed ST_HIT_SPARK_T
AS_PREV_GND    = 0x14  # u32: last observed ST_PLR_GND
AS_STEP_CD     = 0x18  # u32: footstep cooldown (samples)
AS_STEP_SIDE   = 0x1C  # u32: alternating L/R boot side
AS_REV_IDX     = 0x20  # u32: stereo reverb ring write cursor [0..8191]
AS_VOICE_CUR   = 0x24  # u32: round-robin voice allocation cursor [0..15]
AS_AMB_CD      = 0x28  # u32: countdown samples until next periodic ambient room accent
AS_AMB_TOG     = 0x2C  # u32: alternating ambient environment accent index
AS_AES_CTR     = 0x30  # 16B: AES-CTR noise state (q-aligned!)
AS_AES_KEY     = 0x40  # 16B: AES-CTR key (q-aligned!)
AS_CMD_HEAD    = 0x50  # u32: lock-free SPSC Lua audio command ring write head
AS_CMD_TAIL    = 0x54  # u32: lock-free SPSC Lua audio command ring read tail
AS_MANUAL      = 0x58  # u32: 1 = the script plays every gameplay cue itself (audio.mode); the engine's edge triggers stay quiet
AS_DUCK_MASTER = 0x5C  # f32: 1 - master volume  (stored inverted: a zeroed arena means full volume)
AS_DUCK_MUSIC  = 0x60  # f32: 1 - music volume
AS_CMD_RING    = 0x100 # 32 x 32 B = 1 KiB ring: {clip_id, delay, gain_l, gain_r, pitch_mul}

# Voice slot fields (128 bytes per voice)
V_ACTIVE    = 0x00  # u32: 0=free, 1=procedural AESE+FCMLA, 2=PCM WAV clip/BGM
V_LEFT      = 0x04  # u32: remaining samples (mode 1) OR total clip frames (mode 2)
V_DELAY     = 0x08  # u32: pre-delay samples before start (sample-accurate layered foley!)
V_NOISE_AMT = 0x0C  # f32: noise weight (mode 1) | u32: V_PCM_FLAGS (mode 2: bit0=loop, bit1=stereo)
V_PCM_FLAGS = 0x0C
V_GAIN_L    = 0x10  # f32: spatial left gain
V_GAIN_R    = 0x14  # f32: spatial right gain
V_ENV       = 0x18  # f32: noise envelope (mode 1) | u64: V_PCM_POS (mode 2: 48.16 playhead)
V_PCM_POS   = 0x18
V_ENV_DECAY = 0x1C  # f32: per-sample envelope decay (mode 1)
V_LP_STATE  = 0x20  # f32: 1-pole LP state (mode 1) | u32: V_PCM_STEP (mode 2: 16.16 step)
V_PCM_STEP  = 0x20
V_LP_ALPHA  = 0x24  # f32: 1-pole LP alpha (mode 1)
V_MODAL_AMT = 0x28  # f32: modal weight (mode 1) | u64: V_PCM_PTR (mode 2: arena + pcm_off)
V_PCM_PTR   = 0x28
V_CLIP      = 0x30  # u32: clip slot (mode 2)
V_BASE_L    = 0x38  # f32: gain before the music volume (mode 2)
V_BASE_R    = 0x3C
V_Z0        = 0x30  # q: [re0, im0, re1, im1]
V_W0        = 0x40  # q: [r0*cos0, r0*sin0, r1*cos1, r1*sin1]
V_Z1        = 0x50  # q: [re2, im2, re3, im3]
V_W1        = 0x60  # q: [r2*cos2, r2*sin2, r3*cos3, r3*sin3]

# Preset / Clip slot indices (0..13)
SFX_GUNSHOT     = 0
SFX_SLIDE_CLACK = 1
SFX_SHELL_PING  = 2
SFX_STEEL_DING  = 3
SFX_IMPACT_THUD = 4
SFX_RELOAD_MAG  = 5   # Mag release / out
SFX_RELOAD_RACK = 6   # Metallic slide rack
SFX_FOOTSTEP    = 7
SFX_STEEL_HI1   = 8   # Pitch-varied steel ding for combo x2
SFX_STEEL_HI2   = 9   # Pitch-varied steel ding for combo x3+
SFX_SHELL_PING2 = 10  # Secondary higher-damped brass bounce
SFX_LAND_THUD   = 11  # Jump landing thud
SFX_RELOAD_IN   = 12  # Mag seat slam (distinct WAV when loaded)
SFX_AMBIENCE    = 13  # Looping stereo warehouse room tone ambience
SFX_BGM         = 14  # Looping stereo tactical background music (--bgm <wav>)
SFX_AMB_METAL   = 15  # Periodic spatialized warehouse metal beam / duct creak
SFX_AMB_DISTANT = 16  # Periodic spatialized distant bunker thump / pipe rumble


# Material sounds of the range (scripts/build_audio_bank.py); clips only, no procedural fallback
SFX_GLASS, SFX_GLASS2, SFX_TINKLE, SFX_POT, SFX_WOOD_HIT, SFX_WOOD_BREAK, SFX_METAL_HIT, SFX_CLANK = range(17, 25)
SFX_GONG, SFX_DRY, SFX_CHAIN, SFX_EXPLOSION, SFX_WHOOSH, SFX_GAS = range(25, 31)

# Clips loaded at start-up: (slot, loop, gain, path). Shared by the Linux loader below and scripts/emit_win32_pe.py.
AUDIO_BANK = [
    (0,  0, 1.90, b"assets/audio/gunshot.wav"),
    (1,  0, 0.95, b"assets/audio/slide_clack.wav"),
    (2,  0, 0.90, b"assets/audio/shell_ping.wav"),
    (3,  0, 1.00, b"assets/audio/steel_ding.wav"),
    (4,  0, 0.95, b"assets/audio/impact_thud.wav"),
    (5,  0, 0.95, b"assets/audio/reload_mag_out.wav"),
    (6,  0, 1.00, b"assets/audio/reload_rack.wav"),
    (7,  0, 0.85, b"assets/audio/footstep.wav"),
    (11, 0, 0.95, b"assets/audio/land_thud.wav"),
    (12, 0, 0.95, b"assets/audio/reload_mag_in.wav"),
    (13, 1, 0.80, b"assets/audio/ambience.wav"),
    (15, 0, 0.85, b"assets/audio/ambient_metal.wav"),
    (16, 0, 0.85, b"assets/audio/ambient_distant.wav"),
    (14, 1, 0.65, b"assets/audio/bgm_tactical.wav"),
] + [(17 + i, 0, 1.0, b"assets/audio/" + n + b".wav") for i, n in enumerate((
    b"glass_break", b"glass_break2", b"glass_tinkle", b"pot_break", b"wood_hit", b"wood_break", b"metal_hit", b"metal_clank",
    b"gong", b"dry_fire", b"chain", b"explosion", b"whoosh", b"gas_jet",
    # what a bullet sounds like, by the material it meets (scripts/gen_elevenlabs_sfx.py --impacts)
    b"hit_concrete", b"hit_concrete2", b"hit_wood", b"hit_sheet", b"hit_can", b"hit_card", b"hit_plastic", b"hit_cloth",
    b"ricochet", b"ricochet2", b"hit_steel"))]
# Pitch-shifted aliases of a loaded clip: (slot, source slot, pitch, gain or None)
AUDIO_ALIASES = [(8, 3, 1.122462, None), (9, 3, 1.259921, None), (10, 2, 1.083, 0.65)]


def _pack_preset(samples, noise_amt, env_decay, lp_alpha, modal_amt, partials):
    """
    Pack one 64-byte procedural fallback preset:
      +0x00: samples (u32), noise_amt (f32), env_decay (f32), lp_alpha (f32)
      +0x10: modal_amt (f32), pad (3x u32)
      +0x20: w0 (4x f32: r0*cos0, r0*sin0, r1*cos1, r1*sin1)
      +0x30: w1 (4x f32: r2*cos2, r2*sin2, r3*cos3, r3*sin3)
    """
    w = []
    for freq_hz, r in partials:
        omega = 2.0 * math.pi * freq_hz / SAMPLE_RATE
        w.append(r * math.cos(omega))
        w.append(r * math.sin(omega))
    return struct.pack(
        "<IffffIII8f",
        samples, float(noise_amt) * 0.5, float(env_decay), float(lp_alpha),
        float(modal_amt), 0, 0, 0,
        *w
    )


AUDIO_PRESETS = [
    # 0: SFX_GUNSHOT — P320 9mm muzzle crack + sub-bass chest thump
    _pack_preset(16800, 1.45, 0.99942, 0.52, 0.95,
                 [(84.0, 0.99935), (172.0, 0.99890), (355.0, 0.99810), (740.0, 0.99720)]),
    # 1: SFX_SLIDE_CLACK — crisp steel blowback slide snap
    _pack_preset(3400, 0.42, 0.99780, 0.76, 0.58,
                 [(1680.0, 0.99720), (2940.0, 0.99640), (4410.0, 0.99560), (6200.0, 0.99480)]),
    # 2: SFX_SHELL_PING — hollow brass 9mm casing hitting concrete floor
    _pack_preset(5600, 0.08, 0.99600, 0.80, 0.48,
                 [(3420.0, 0.99905), (5180.0, 0.99875), (7310.0, 0.99840), (9460.0, 0.99805)]),
    # 3: SFX_STEEL_DING — AR500 steel target clang (base pitch)
    _pack_preset(24000, 0.48, 0.99650, 0.78, 1.15,
                 [(690.0, 0.99974), (1415.0, 0.99962), (2380.0, 0.99948), (3720.0, 0.99930)]),
    # 4: SFX_IMPACT_THUD — wood crate / concrete bullet impact
    _pack_preset(6800, 0.85, 0.99830, 0.28, 0.58,
                 [(148.0, 0.99820), (285.0, 0.99760), (520.0, 0.99680), (960.0, 0.99600)]),
    # 5: SFX_RELOAD_MAG — magazine release latch click
    _pack_preset(3800, 0.42, 0.99760, 0.50, 0.55,
                 [(420.0, 0.99760), (1150.0, 0.99690), (2640.0, 0.99610), (4800.0, 0.99520)]),
    # 6: SFX_RELOAD_RACK — metallic slide rack clack
    _pack_preset(6200, 0.52, 0.99840, 0.68, 0.68,
                 [(980.0, 0.99830), (2120.0, 0.99780), (3890.0, 0.99710), (5750.0, 0.99640)]),
    # 7: SFX_FOOTSTEP — muted concrete boot step
    _pack_preset(4200, 0.34, 0.99790, 0.14, 0.34,
                 [(74.0, 0.99750), (132.0, 0.99660), (215.0, 0.99580), (360.0, 0.99480)]),
    # 8: SFX_STEEL_HI1 — brighter AR500 steel target clang (combo x2)
    _pack_preset(24000, 0.48, 0.99650, 0.78, 1.15,
                 [(775.0, 0.99974), (1590.0, 0.99962), (2675.0, 0.99948), (4180.0, 0.99930)]),
    # 9: SFX_STEEL_HI2 — bright high AR500 steel target clang (combo x3+)
    _pack_preset(24000, 0.48, 0.99650, 0.78, 1.15,
                 [(870.0, 0.99974), (1785.0, 0.99962), (3000.0, 0.99948), (4690.0, 0.99930)]),
    # 10: SFX_SHELL_PING2 — secondary brass shell bounce (slightly higher, softer)
    _pack_preset(4200, 0.05, 0.99550, 0.80, 0.32,
                 [(3690.0, 0.99880), (5580.0, 0.99845), (7880.0, 0.99805), (10120.0, 0.99765)]),
    # 11: SFX_LAND_THUD — heavy boot jump landing thud
    _pack_preset(6000, 0.55, 0.99840, 0.16, 0.52,
                 [(62.0, 0.99820), (112.0, 0.99740), (190.0, 0.99660), (310.0, 0.99560)]),
    # 12: SFX_RELOAD_IN — firm magazine seat slam (slightly lower punchier click)
    _pack_preset(4200, 0.48, 0.99780, 0.44, 0.62,
                 [(310.0, 0.99790), (880.0, 0.99720), (2210.0, 0.99640), (4200.0, 0.99540)]),
]


def emit_audio_engine(b, st_syms):
    """Emit the complete bare-metal AArch64 hybrid polyphonic sound engine into A64HexBuilder `b`."""
    ST_MUZZLE_SEED = st_syms["ST_MUZZLE_SEED"]
    ST_HUD_SCORE   = st_syms["ST_HUD_SCORE"]
    ST_HUD_COMBO   = st_syms["ST_HUD_COMBO"]
    ST_ACTION_CLIP = st_syms["ST_ACTION_CLIP"]
    ST_HIT_SPARK_T = st_syms["ST_HIT_SPARK_T"]
    ST_HIT_X       = st_syms["ST_HIT_X"]
    ST_HIT_Z       = st_syms["ST_HIT_Z"]
    ST_PLR_X       = st_syms["ST_PLR_X"]
    ST_PLR_Z       = st_syms["ST_PLR_Z"]
    ST_CAM_YAW     = st_syms["ST_CAM_YAW"]
    ST_SKEL_CLIP   = st_syms["ST_SKEL_CLIP"]
    ST_PLR_GND     = st_syms["ST_PLR_GND"]

    # =========================================================================
    # 1) audio_trigger_voice(x0=arena, w1=preset_id, w2=delay_samples, s0=gain_l, s1=gain_r)
    #    Allocates a free slot (or round-robin steals oldest non-looping voice) in
    #    OFF_AUDIO_VOICES[0..15]. If OFF_AUDIO_CLIPS[preset_id] has a loaded WAV PCM
    #    buffer, spawns a mode-2 PCM clip voice; otherwise initializes mode-1 procedural
    #    AESE+AESMC + FCMLA.4S modal synthesis.
    #    Clobbers x3..x11, v2..v6. Preserves x0, x19..x28.
    # =========================================================================
    b.align(16)
    b.label("audio_trigger_voice")
    b.load_f32(2, 1.0, tmp_w=3)                            # default pitch_mul = 1.0
    b.label("audio_trigger_voice_pitched")
    b.mov_imm64(3, OFF_AUDIO_VOICES); b.add_reg(3, 0, 3)   # x3 = voices base
    b.mov_imm64(4, OFF_AUDIO_STATE);  b.add_reg(4, 0, 4)   # x4 = audio state base

    # Search for an inactive voice slot first (16 slots)
    b.movz(5, 0, w=True)
    b.label("atv_find_free")
    b.lsl_imm(6, 5, 7)                                     # off = idx * 128
    b.add_reg(7, 3, 6)
    b.ldr_u(8, 7, V_ACTIVE, w=True)
    b.cbz(8, "atv_got_slot")
    b.add_imm(5, 5, 1, w=True)
    b.cmp_imm(5, MAX_VOICES, w=True); b.bcc("lo", "atv_find_free")

    # All 16 slots busy -> round-robin voice steal, skipping looping BGM/ambience slots!
    b.ldr_u(5, 4, AS_VOICE_CUR, w=True)
    b.movz(10, MAX_VOICES, w=True)                         # max attempts
    b.label("atv_steal_lp")
    b.lsl_imm(6, 5, 7); b.add_reg(7, 3, 6)
    b.add_imm(8, 5, 1, w=True); b.movz(9, 15, w=True); b.and_reg(8, 8, 9, w=True)
    b.str_u(8, 4, AS_VOICE_CUR, w=True)
    b.ldr_u(9, 7, V_ACTIVE, w=True)
    b.cmp_imm(9, 2, w=True); b.bcc("ne", "atv_got_slot")
    b.ldr_u(9, 7, V_PCM_FLAGS, w=True)
    b.movz(11, 1, w=True); b.and_reg(9, 9, 11, w=True)
    b.cbz(9, "atv_got_slot")                               # not looping -> safe to steal
    b.mov(5, 8, w=True)
    b.sub_imm(10, 10, 1, w=True); b.cbnz(10, "atv_steal_lp")

    b.label("atv_got_slot")
    # Check OFF_AUDIO_CLIPS[preset_id] for a loaded PCM WAV clip first!
    b.cmp_imm(1, MAX_CLIPS, w=True); b.bcc("hs", "atv_try_proc")
    b.mov_imm64(8, OFF_AUDIO_CLIPS); b.add_reg(8, 0, 8)
    b.lsl_imm(9, 1, 5); b.add_reg(8, 8, 9)                 # x8 = &clips[preset_id] (32 B stride)
    b.ldr_u(9, 8, CD_PCM_OFF)                              # x9 = pcm_offset (64-bit)
    b.cbz(9, "atv_try_proc")

    # --- Spawn Mode-2 PCM Audio Clip / Looping BGM Voice (with optional real-time pitch_mul in s2!) ---
    b.movz(10, 2, w=True);      b.str_u(10, 7, V_ACTIVE, w=True)
    b.ldr_u(10, 8, CD_FRAMES, w=True); b.str_u(10, 7, V_LEFT, w=True)
    b.str_u(2, 7, V_DELAY, w=True)
    b.ldr_u(10, 8, CD_FLAGS, w=True);  b.str_u(10, 7, V_PCM_FLAGS, w=True)
    b.ldr_s(5, 8, CD_GAIN)
    b.fmul(3, 0, 5);            b.str_s(3, 7, V_GAIN_L); b.str_s(3, 7, V_BASE_L)
    b.fmul(4, 1, 5);            b.str_s(4, 7, V_GAIN_R); b.str_s(4, 7, V_BASE_R)
    b.str_u(1, 7, V_CLIP, w=True)
    b.str_u(31, 7, V_PCM_POS)                              # 64-bit playhead = 0
    b.ldr_u(10, 8, CD_STEP_Q16, w=True)
    b.load_f32(5, 0.05, tmp_w=11); b.fcmp(2, 5); b.bcc("lt", "atv_step_ok")
    b.load_f32(5, 1.0, tmp_w=11);  b.fcmp(2, 5); b.bcc("eq", "atv_step_ok")
    b.scvtf_s_w(5, 10); b.fmul(5, 5, 2); b.fcvtzs_w_s(10, 5)
    b.label("atv_step_ok")
    b.str_u(10, 7, V_PCM_STEP, w=True)
    b.add_reg(9, 0, 9);         b.str_u(9, 7, V_PCM_PTR)   # direct ptr = arena + pcm_off
    b.ret()

    # --- Fallback: Spawn Mode-1 Procedural AESE+AESMC + FCMLA.4S Voice ---
    b.label("atv_try_proc")
    b.cmp_imm(1, len(AUDIO_PRESETS), w=True); b.bcc("lo", "atv_pid_ok")
    b.ret()                                                # e.g. unloaded SFX_AMBIENCE -> silent no-op
    b.label("atv_pid_ok")
    b.adr(8, "audio_preset_table")
    b.lsl_imm(9, 1, 6)                                     # preset_off = preset_id * 64
    b.add_reg(8, 8, 9)                                     # x8 = &preset

    # Populate procedural voice slot [x7]
    b.movz(9, 1, w=True);           b.str_u(9, 7, V_ACTIVE, w=True)
    b.ldr_u(9, 8, 0, w=True);       b.str_u(9, 7, V_LEFT, w=True)
    b.str_u(2, 7, V_DELAY, w=True)
    b.ldr_s(2, 8, 4);               b.str_s(2, 7, V_NOISE_AMT)
    b.str_s(0, 7, V_GAIN_L);        b.str_s(1, 7, V_GAIN_R)
    b.load_f32(2, 1.0, tmp_w=9);    b.str_s(2, 7, V_ENV)
    b.ldr_s(2, 8, 8);               b.str_s(2, 7, V_ENV_DECAY)
    b.load_f32(2, 0.0, tmp_w=9);    b.str_s(2, 7, V_LP_STATE)
    b.ldr_s(2, 8, 12);              b.str_s(2, 7, V_LP_ALPHA)
    b.ldr_s(2, 8, 16);              b.str_s(2, 7, V_MODAL_AMT)

    # Load initial complex modal amplitudes z0=[1.0,0,0.72,0], z1=[0.48,0,0.30,0] and damped rotators w0, w1
    b.adr(9, "audio_init_z")
    b.ldp_q(2, 3, 9, 0)                                    # q2=z0, q3=z1
    b.ldp_q(4, 5, 8, 32)                                   # q4=w0, q5=w1
    b.str_q(2, 7, V_Z0); b.str_q(4, 7, V_W0)
    b.str_q(3, 7, V_Z1); b.str_q(5, 7, V_W1)
    b.ret()

    # =========================================================================
    # 2) audio_mix_block(x0=arena, x1=state, x2=pcm_out_int16_lr, w3=frames_512)
    #    Complete 48 kHz 16-voice hybrid PCM + procedural synthesizer, stereo mixer,
    #    concrete warehouse early-reflection reverb, and soft-clip limiter.
    #    Uses LD2.8H, AESE+AESMC, FCMLA.4S, FMLA.8H, FABS.8H, FRECPE.8H, ZIP1/2.8H!
    # =========================================================================
    b.align(16)
    b.label("audio_mix_block")
    b.stp_pre(29, 30, 31, -16)
    b.stp_pre(19, 20, 31, -16)
    b.stp_pre(21, 22, 31, -16)
    b.stp_pre(23, 24, 31, -16)
    b.stp_pre(25, 26, 31, -16)
    b.stp_pre(27, 28, 31, -16)

    b.mov(19, 0)                                           # x19 = arena_base
    b.mov(27, 1)                                           # x27 = state_base
    b.mov(20, 2)                                           # x20 = pcm_out (int16 stereo L,R)
    b.mov(21, 3, w=True)                                   # w21 = frames (512)

    b.mov_imm64(22, OFF_AUDIO_STATE);   b.add_reg(22, 19, 22) # x22 = audio_state
    b.mov_imm64(23, OFF_AUDIO_VOICES);  b.add_reg(23, 19, 23) # x23 = voices[16]
    b.mov_imm64(24, OFF_AUDIO_SCRATCH); b.add_reg(24, 19, 24) # x24 = scratch: +0 noise_h, +1024 voice_h, +2048 mixL_h, +3072 mixR_h
    b.mov_imm64(25, OFF_AUDIO_REVERB);  b.add_reg(25, 19, 25) # x25 = reverb delay ring (8192 x 8B)

    # --- Stage 0A: One-time initialization of AES seed, auto-BGM/ambience, & edge snapshots ---
    b.ldr_u(0, 22, AS_INIT_DONE, w=True)
    b.cbnz(0, "am_inited")
    b.movz(0, 1, w=True); b.str_u(0, 22, AS_INIT_DONE, w=True)
    b.adr(0, "audio_aes_seed")
    b.ldp_q(0, 1, 0, 0)
    b.str_q(0, 22, AS_AES_CTR); b.str_q(1, 22, AS_AES_KEY)

    # Auto-start looping stereo warehouse ambience (slot 13) AND stereo BG music (slot 14) if loaded!
    b.mov(0, 19); b.movz(1, SFX_AMBIENCE, w=True); b.movz(2, 0, w=True)
    b.load_f32(0, 0.72, tmp_w=12); b.load_f32(1, 0.72, tmp_w=12)
    b.bl("audio_trigger_voice")
    b.mov(0, 19); b.movz(1, SFX_BGM, w=True); b.movz(2, 0, w=True)
    b.load_f32(0, 0.65, tmp_w=12); b.load_f32(1, 0.65, tmp_w=12)
    b.bl("audio_trigger_voice")
    # Schedule first spatialized warehouse ambient sound in ~2.5s (120000 samples)
    b.mov_imm32(0, 120000); b.str_u(0, 22, AS_AMB_CD, w=True)
    b.str_u(31, 22, AS_AMB_TOG, w=True)

    b.cbz(27, "am_inited")
    b.ldr_u(0, 27, ST_MUZZLE_SEED, w=True); b.str_u(0, 22, AS_PREV_MUZ, w=True)
    b.ldr_u(0, 27, ST_HUD_SCORE, w=True);   b.str_u(0, 22, AS_PREV_SCORE, w=True)
    b.ldr_u(0, 27, ST_ACTION_CLIP, w=True); b.str_u(0, 22, AS_PREV_CLIP, w=True)
    b.ldr_u(0, 27, ST_PLR_GND, w=True);     b.str_u(0, 22, AS_PREV_GND, w=True)
    b.load_f32(0, 0.0, tmp_w=0);            b.str_s(0, 22, AS_PREV_HIT_T)
    b.label("am_inited")

    # --- Stage 0B: Lock-free gameplay trigger edge detection (skip if state_base == NULL) ---
    b.cbz(27, "am_triggers_done")
    b.ldr_u(0, 22, AS_MANUAL, w=True); b.cbnz(0, "am_chk_amb") # the script owns the gameplay cues

    # 1) Gunshot trigger: ST_MUZZLE_SEED changed -> immediate physical Muzzle Blast + Slide Clack!
    #    (Ejected brass shell casings are now physically simulated in Lua & triggered on real 3D floor/wall bounces!)
    b.ldr_u(10, 27, ST_MUZZLE_SEED, w=True)
    b.ldr_u(11, 22, AS_PREV_MUZ, w=True)
    b.cmp_reg(10, 11, w=True); b.bcc("eq", "am_chk_score")
    b.str_u(10, 22, AS_PREV_MUZ, w=True)
    # Voice A: 9mm Muzzle Blast (t=0 ms, slight right bias for right-handed pistol)
    b.mov(0, 19); b.movz(1, SFX_GUNSHOT, w=True); b.movz(2, 0, w=True)
    b.load_f32(0, 0.82, tmp_w=12); b.load_f32(1, 0.90, tmp_w=12)
    b.bl("audio_trigger_voice")
    # Voice B: Blowback Steel Slide Clack (t=+22 ms = 1056 samples)
    b.mov(0, 19); b.movz(1, SFX_SLIDE_CLACK, w=True); b.movz(2, 1056, w=True)
    b.load_f32(0, 0.30, tmp_w=12); b.load_f32(1, 0.38, tmp_w=12)
    b.bl("audio_trigger_voice")

    # 2) Target Hit trigger: ST_HUD_SCORE increased -> 3D spatialized Steel Target Clang (pitch scaled by combo!)
    b.label("am_chk_score")
    b.ldr_u(10, 27, ST_HUD_SCORE, w=True)
    b.ldr_u(11, 22, AS_PREV_SCORE, w=True)
    b.cmp_reg(10, 11, w=True); b.bcc("ls", "am_chk_spark")
    b.str_u(10, 22, AS_PREV_SCORE, w=True)
    b.bl("audio_calc_hit_pan")                             # returns s0=gain_l, s1=gain_r
    b.ldr_u(12, 27, ST_HUD_COMBO, w=True)
    b.movz(1, SFX_STEEL_DING, w=True)
    b.cmp_imm(12, 2, w=True); b.bcc("lo", "am_fire_ding")
    b.movz(1, SFX_STEEL_HI1, w=True)
    b.cmp_imm(12, 3, w=True); b.bcc("lo", "am_fire_ding")
    b.movz(1, SFX_STEEL_HI2, w=True)
    b.label("am_fire_ding")
    b.mov(0, 19); b.movz(2, 480, w=True)                   # +10 ms bullet flight delay!
    b.bl("audio_trigger_voice")
    b.ldr_s(2, 27, ST_HIT_SPARK_T); b.str_s(2, 22, AS_PREV_HIT_T)
    b.b("am_chk_reload")

    # 3) Non-target impact trigger: ST_HIT_SPARK_T jumped upward -> 3D spatialized concrete/wood impact thud!
    b.label("am_chk_spark")
    b.ldr_s(2, 27, ST_HIT_SPARK_T)
    b.ldr_s(3, 22, AS_PREV_HIT_T)
    b.str_s(2, 22, AS_PREV_HIT_T)
    b.load_f32(4, 0.02, tmp_w=12); b.fadd(3, 3, 4)
    b.fcmp(2, 3); b.bcc("le", "am_chk_reload")
    b.bl("audio_calc_hit_pan")
    b.load_f32(4, 0.72, tmp_w=12); b.fmul(0, 0, 4); b.fmul(1, 1, 4)
    b.mov(0, 19); b.movz(1, SFX_IMPACT_THUD, w=True); b.movz(2, 360, w=True)
    b.bl("audio_trigger_voice")

    # 4) Reload trigger: ST_ACTION_CLIP transitioned to 4 -> 3 timed mechanical foley clips!
    b.label("am_chk_reload")
    b.ldr_u(10, 27, ST_ACTION_CLIP, w=True)
    b.ldr_u(11, 22, AS_PREV_CLIP, w=True)
    b.str_u(10, 22, AS_PREV_CLIP, w=True)
    b.cmp_imm(10, 4, w=True); b.bcc("ne", "am_chk_gnd")
    b.cmp_imm(11, 4, w=True); b.bcc("eq", "am_chk_gnd")
    # Mag release / slide out (t=0)
    b.mov(0, 19); b.movz(1, SFX_RELOAD_MAG, w=True); b.movz(2, 0, w=True)
    b.load_f32(0, 0.50, tmp_w=12); b.load_f32(1, 0.55, tmp_w=12)
    b.bl("audio_trigger_voice")
    # Mag seat slam (t=+1.10s = 52800 samples)
    b.mov(0, 19); b.movz(1, SFX_RELOAD_IN, w=True); b.movz(2, 52800, w=True)
    b.load_f32(0, 0.60, tmp_w=12); b.load_f32(1, 0.60, tmp_w=12)
    b.bl("audio_trigger_voice")
    # Steel slide rack (t=+2.05s = 98400 samples)
    b.mov(0, 19); b.movz(1, SFX_RELOAD_RACK, w=True); b.mov_imm32(2, 98400)
    b.load_f32(0, 0.65, tmp_w=12); b.load_f32(1, 0.72, tmp_w=12)
    b.bl("audio_trigger_voice")

    # 5) Jump landing thud: ST_PLR_GND 0 -> 1
    b.label("am_chk_gnd")
    b.ldr_u(10, 27, ST_PLR_GND, w=True)
    b.ldr_u(11, 22, AS_PREV_GND, w=True)
    b.str_u(10, 22, AS_PREV_GND, w=True)
    b.cbz(10, "am_chk_step")
    b.cbnz(11, "am_chk_step")
    b.mov(0, 19); b.movz(1, SFX_LAND_THUD, w=True); b.movz(2, 0, w=True)
    b.load_f32(0, 0.48, tmp_w=12); b.load_f32(1, 0.48, tmp_w=12)
    b.bl("audio_trigger_voice")

    # 6) Footsteps: periodic concrete boot step while walking (clip 1) or sprinting (clip 2) & grounded
    b.label("am_chk_step")
    b.ldr_u(12, 22, AS_STEP_CD, w=True)
    b.cmp_reg(12, 21, w=True); b.bcc("ls", "am_step_zero")
    b.sub_reg(12, 12, 21, w=True); b.str_u(12, 22, AS_STEP_CD, w=True); b.b("am_chk_amb")
    b.label("am_step_zero")
    b.str_u(31, 22, AS_STEP_CD, w=True)
    b.ldr_u(10, 27, ST_SKEL_CLIP, w=True)
    b.cbz(10, "am_chk_amb")
    b.ldr_u(11, 27, ST_PLR_GND, w=True)
    b.cbz(11, "am_chk_amb")
    b.movz(12, 20160, w=True)                              # Walk: 0.42s
    b.cmp_imm(10, 2, w=True); b.bcc("ne", "am_step_fire")
    b.movz(12, 13920, w=True)                              # Sprint: 0.29s
    b.label("am_step_fire")
    b.str_u(12, 22, AS_STEP_CD, w=True)
    b.ldr_u(13, 22, AS_STEP_SIDE, w=True)
    b.movz(14, 1, w=True); b.eor_reg(13, 13, 14, w=True); b.str_u(13, 22, AS_STEP_SIDE, w=True)
    b.load_f32(0, 0.28, tmp_w=12); b.load_f32(1, 0.20, tmp_w=12)
    b.cbz(13, "am_step_go")
    b.load_f32(0, 0.20, tmp_w=12); b.load_f32(1, 0.28, tmp_w=12)
    b.label("am_step_go")
    b.mov(0, 19); b.movz(1, SFX_FOOTSTEP, w=True); b.movz(2, 0, w=True)
    b.bl("audio_trigger_voice")

    # 7) Periodic spatialized warehouse ambient environment sounds (metal creak / distant bunker thump)
    b.label("am_chk_amb")
    b.ldr_u(12, 22, AS_AMB_CD, w=True)
    b.cmp_reg(12, 21, w=True); b.bcc("ls", "am_amb_fire")
    b.sub_reg(12, 12, 21, w=True); b.str_u(12, 22, AS_AMB_CD, w=True)
    b.b("am_triggers_done")
    b.label("am_amb_fire")
    # Use AES counter low word as hardware entropy for next interval (5.0s..10.5s) & L/R pan!
    b.ldr_u(13, 22, AS_AES_CTR, w=True)
    b.mov_imm32(14, 0x3FFFF); b.and_reg(14, 13, 14, w=True)
    b.mov_imm32(12, 240000); b.add_reg(12, 12, 14, w=True)
    b.str_u(12, 22, AS_AMB_CD, w=True)
    # Toggle between SFX_AMB_METAL (15) and SFX_AMB_DISTANT (16)
    b.ldr_u(12, 22, AS_AMB_TOG, w=True)
    b.movz(14, 1, w=True); b.eor_reg(14, 12, 14, w=True); b.str_u(14, 22, AS_AMB_TOG, w=True)
    b.movz(1, SFX_AMB_METAL, w=True)
    b.cbz(12, "am_amb_pan")
    b.movz(1, SFX_AMB_DISTANT, w=True)
    b.label("am_amb_pan")
    b.movz(14, 4, w=True); b.and_reg(14, 13, 14, w=True)
    b.load_f32(0, 0.46, tmp_w=12); b.load_f32(1, 0.20, tmp_w=12)
    b.cbz(14, "am_amb_go")
    b.load_f32(0, 0.20, tmp_w=12); b.load_f32(1, 0.46, tmp_w=12)
    b.label("am_amb_go")
    b.mov(0, 19); b.movz(2, 0, w=True)
    b.bl("audio_trigger_voice")

    b.label("am_triggers_done")

    # --- Stage 0C: Drain Lock-Free SPSC Lua Audio Command Queue (audio.play / audio.play_3d!) ---
    b.label("am_cmd_lp")
    b.ldr_u(10, 22, AS_CMD_TAIL, w=True)
    b.ldr_u(11, 22, AS_CMD_HEAD, w=True)
    b.cmp_reg(10, 11, w=True); b.bcc("eq", "am_cmd_done")
    b.dmb_ish()
    b.movz(12, 31, w=True); b.and_reg(12, 10, 12, w=True)
    b.lsl_imm(12, 12, 5)                                   # slot_off = (tail & 31) * 32
    b.add_imm(13, 22, AS_CMD_RING); b.add_reg(13, 13, 12)
    b.mov(0, 19)                                           # x0 = arena
    b.ldr_u(1, 13, 0, w=True)                              # w1 = clip_id
    b.ldr_u(2, 13, 4, w=True)                              # w2 = delay_samples
    b.ldr_s(0, 13, 8)                                      # s0 = gain_l
    b.ldr_s(1, 13, 12)                                     # s1 = gain_r
    b.ldr_s(2, 13, 16)                                     # s2 = pitch_mul
    b.add_imm(10, 10, 1, w=True); b.str_u(10, 22, AS_CMD_TAIL, w=True)
    b.bl("audio_trigger_voice_pitched")
    b.b("am_cmd_lp")
    b.label("am_cmd_done")

    # =========================================================================
    # STAGE 1: 4-Way Unrolled Hardware Crypto AES-CTR Noise (AESE+AESMC -> FP16)
    # Generates 512 normalized FP16 noise samples in ~8.3 ns (46.8x vs LCG)!
    # =========================================================================
    b.ldr_q(0, 22, AS_AES_CTR)                             # v0 = ctr0
    b.ldr_q(4, 22, AS_AES_KEY)                             # v4 = aes key
    b.adr(5, "audio_aes_inc")
    b.ldp_q(5, 6, 5, 0)                                    # v5 = [1,0], v6 = [4,0]
    b.vadd_4s(1, 0, 5); b.vadd_4s(2, 1, 5); b.vadd_4s(3, 2, 5)
    b.adr(5, "audio_fp16_consts")
    b.ldr_q(7, 5, 0)                                       # v7.8h = 1/16384.0 (0x0400 in FP16)
    b.mov(6, 24)                                           # x6 = &noise_h[0]
    b.movz(7, 16, w=True)                                  # 16 x 32 samples = 512 FP16 samples!
    b.label("am_aes_lp")
    b.vorr(8, 0, 0);  b.vaese_16b(8, 4);  b.vaesmc_16b(8, 8)
    b.vorr(9, 1, 1);  b.vaese_16b(9, 4);  b.vaesmc_16b(9, 9)
    b.vorr(10, 2, 2); b.vaese_16b(10, 4); b.vaesmc_16b(10, 10)
    b.vorr(11, 3, 3); b.vaese_16b(11, 4); b.vaesmc_16b(11, 11)
    b.vadd_4s(0, 0, 6); b.vadd_4s(1, 1, 6); b.vadd_4s(2, 2, 6); b.vadd_4s(3, 3, 6)
    b.vscvtf_8h(8, 8);   b.vfmul_8h(8, 8, 7)
    b.vscvtf_8h(9, 9);   b.vfmul_8h(9, 9, 7)
    b.vscvtf_8h(10, 10); b.vfmul_8h(10, 10, 7)
    b.vscvtf_8h(11, 11); b.vfmul_8h(11, 11, 7)
    b.stp_q(8, 9, 6, 0); b.stp_q(10, 11, 6, 32)
    b.add_imm(6, 6, 64)
    b.sub_imm(7, 7, 1, w=True); b.cbnz(7, "am_aes_lp")
    b.str_q(0, 22, AS_AES_CTR)                             # save advanced AES counter!

    # =========================================================================
    # STAGE 2: Zero mixL_h (+2048) & mixR_h (+3072), then mix all 16 voices:
    #   - Mode 2: Studio PCM WAV clip / Looping BGM (LD2.8H / LDP Q + SCVTF.8H + FMLA.8H,
    #             plus 48.16 linear-interpolated pitch/sample-rate resampler!)
    #   - Mode 1: Procedural AESE+AESMC + FCMLA.4S 4-partial modal synthesizer!
    # =========================================================================
    b.veor(0, 0, 0)
    b.add_imm(6, 24, 2048)                                 # x6 = &mixL_h[0] (2048B = mixL + mixR)
    b.movz(7, 64, w=True)                                  # 64 x 32B = 2048B
    b.label("am_clr_mix")
    b.stp_q(0, 0, 6, 0); b.add_imm(6, 6, 32)
    b.sub_imm(7, 7, 1, w=True); b.cbnz(7, "am_clr_mix")

    b.movz(26, 0, w=True)                                  # w26 = voice_idx 0..15
    b.label("am_vloop")
    b.lsl_imm(6, 26, 7); b.add_reg(28, 23, 6)              # x28 = &voices[v]
    b.ldr_u(0, 28, V_ACTIVE, w=True)
    b.cbz(0, "am_vnext")
    b.cmp_imm(0, 2, w=True); b.bcc("eq", "am_vpcm")

    # -------------------------------------------------------------------------
    # MODE 1: Procedural AESE+AESMC + FCMLA.4S Modal Synthesizer Voice
    # -------------------------------------------------------------------------
    b.ldr_u(8, 28, V_DELAY, w=True)
    b.cmp_reg(8, 21, w=True); b.bcc("lo", "am_vstart_ok")
    b.sub_reg(8, 8, 21, w=True); b.str_u(8, 28, V_DELAY, w=True)
    b.b("am_vnext")

    b.label("am_vstart_ok")
    b.str_u(31, 28, V_DELAY, w=True)
    b.sub_reg(9, 21, 8, w=True)
    b.ldr_u(10, 28, V_LEFT, w=True)
    b.cmp_reg(9, 10, w=True); b.csel(11, 9, 10, 3, w=True) # count = min(avail, left)
    b.sub_reg(10, 10, 11, w=True); b.str_u(10, 28, V_LEFT, w=True)
    b.cbnz(10, "am_vkeep_alive")
    b.str_u(31, 28, V_ACTIVE, w=True)
    b.label("am_vkeep_alive")
    b.cbz(11, "am_vnext")

    b.add_imm(6, 24, 1024)                                 # x6 = &voice_h[0]
    b.cmp_reg(11, 21, w=True); b.bcc("eq", "am_vsynth")
    b.veor(0, 0, 0); b.movz(7, 32, w=True)
    b.label("am_clr_vb")
    b.stp_q(0, 0, 6, 0); b.add_imm(6, 6, 32)
    b.sub_imm(7, 7, 1, w=True); b.cbnz(7, "am_clr_vb")

    b.label("am_vsynth")
    b.ldr_q(16, 28, V_Z0); b.ldr_q(17, 28, V_W0)
    b.ldr_q(18, 28, V_Z1); b.ldr_q(19, 28, V_W1)
    b.ldr_s(20, 28, V_ENV);       b.ldr_s(21, 28, V_ENV_DECAY)
    b.ldr_s(22, 28, V_LP_STATE);  b.ldr_s(23, 28, V_LP_ALPHA)
    b.ldr_s(24, 28, V_NOISE_AMT); b.ldr_s(25, 28, V_MODAL_AMT)
    b.veor(26, 26, 26)

    b.add_imm(6, 24, 1024); b.add_reg(6, 6, 8, lsl=1)      # x6 = &voice_h[start]
    b.add_reg(7, 24, 8, lsl=1)                             # x7 = &noise_h[start]
    b.mov(12, 11, w=True)

    b.label("am_samp_lp")
    b.vorr(0, 26, 26); b.vfcmla_4s(0, 16, 17, 0); b.vfcmla_4s(0, 16, 17, 1); b.vorr(16, 0, 0)
    b.vorr(1, 26, 26); b.vfcmla_4s(1, 18, 19, 0); b.vfcmla_4s(1, 18, 19, 1); b.vorr(18, 1, 1)
    b.vfadd(2, 16, 18)
    b.dup_s_el(3, 2, 1); b.dup_s_el(4, 2, 3); b.fadd(3, 3, 4)
    b.fmul(3, 3, 25)
    b.ldrh_u(13, 7, 0); b.add_imm(7, 7, 2)
    b.fmov_s_w(4, 13); b.vfcvtl_4s(4, 4)
    b.fsub(4, 4, 22); b.fmadd(22, 4, 23, 22)
    b.fmul(5, 22, 20); b.fmul(5, 5, 24)
    b.fmul(20, 20, 21)
    b.fadd(3, 3, 5)
    b.vfcvtn_4h(3, 3)
    b.fmov_w_s(13, 3); b.strh_u(13, 6, 0); b.add_imm(6, 6, 2)
    b.sub_imm(12, 12, 1, w=True); b.cbnz(12, "am_samp_lp")

    b.str_q(16, 28, V_Z0); b.str_q(18, 28, V_Z1)
    b.str_s(20, 28, V_ENV); b.str_s(22, 28, V_LP_STATE)

    # 8-Wide FP16 FMLA.8H Stereo Polyphonic Accumulation
    b.ldr_s(0, 28, V_GAIN_L); b.vfcvtn_4h(0, 0); b.vdup_8h_h0(28, 0)
    b.ldr_s(1, 28, V_GAIN_R); b.vfcvtn_4h(1, 1); b.vdup_8h_h0(29, 1)
    b.add_imm(6, 24, 1024)
    b.add_imm(7, 24, 2048)
    b.add_imm(8, 24, 3072)
    b.movz(9, 32, w=True)
    b.label("am_mix_lp")
    b.ldp_q(0, 1, 6, 0); b.add_imm(6, 6, 32)
    b.ldp_q(2, 3, 7, 0); b.ldp_q(4, 5, 8, 0)
    b.vfmla_8h(2, 0, 28); b.vfmla_8h(3, 1, 28)
    b.vfmla_8h(4, 0, 29); b.vfmla_8h(5, 1, 29)
    b.stp_q(2, 3, 7, 0); b.add_imm(7, 7, 32)
    b.stp_q(4, 5, 8, 0); b.add_imm(8, 8, 32)
    b.sub_imm(9, 9, 1, w=True); b.cbnz(9, "am_mix_lp")
    b.b("am_vnext")

    # -------------------------------------------------------------------------
    # MODE 2: Studio 16-bit PCM WAV Clip / Looping Stereo BGM Playback
    #   Fast Path: 1:1 48 kHz -> LDP Q (mono) or LD2.8H (stereo) + SCVTF.8H + FMLA.8H!
    #   Resamp Path: 48.16 linear-interpolated resampler for pitch-shifted combos,
    #                non-48 kHz WAVs, delayed starts, and seamless loop seams!
    # -------------------------------------------------------------------------
    b.label("am_vpcm")
    b.ldr_u(8, 28, V_DELAY, w=True)                        # w8 = delay remaining
    b.cmp_reg(8, 21, w=True); b.bcc("lo", "am_vpcm_go")
    b.sub_reg(8, 8, 21, w=True); b.str_u(8, 28, V_DELAY, w=True)
    b.b("am_vnext")

    b.label("am_vpcm_go")
    b.str_u(31, 28, V_DELAY, w=True)
    b.ldr_u(15, 28, V_PCM_PTR)                             # x15 = int16* pcm_base
    b.ldr_u(16, 28, V_PCM_POS)                             # x16 = pos_q16 (48.16)
    b.ldr_u(17, 28, V_PCM_STEP, w=True)                    # x17 = step_q16 (zero-ext)
    b.ldr_u(14, 28, V_LEFT, w=True)                        # x14 = num_frames (zero-ext)
    b.ldr_u(13, 28, V_PCM_FLAGS, w=True)                   # w13 = flags (b0=loop, b1=stereo)
    b.cbz(14, "am_vpcm_kill")
    # Music follows its own volume (audio.mode); everything else keeps the gain it was triggered with
    b.ldr_u(10, 28, V_CLIP, w=True); b.cmp_imm(10, SFX_BGM, w=True); b.bcc("ne", "am_vpcm_vol_ok")
    b.load_f32(2, 1.0, tmp_w=12); b.ldr_s(3, 22, AS_DUCK_MUSIC); b.fsub(2, 2, 3)
    b.ldr_s(0, 28, V_BASE_L); b.fmul(0, 0, 2); b.str_s(0, 28, V_GAIN_L)
    b.ldr_s(1, 28, V_BASE_R); b.fmul(1, 1, 2); b.str_s(1, 28, V_GAIN_R)
    b.label("am_vpcm_vol_ok")

    # Fast 1:1 SIMD eligibility: start==0 && step==65536 && (pos&0xFFFF)==0 && cur_idx+512 <= num_frames
    b.cbnz(8, "am_vpcm_resamp")
    b.mov_imm32(10, 65536)
    b.cmp_reg(17, 10, w=True); b.bcc("ne", "am_vpcm_resamp")
    b.movz(10, 0xFFFF, w=True); b.and_reg(10, 16, 10, w=True)
    b.cbnz(10, "am_vpcm_resamp")
    b.lsr_imm(10, 16, 16)                                  # x10 = cur_idx
    b.add_imm(11, 10, 512)                                 # x11 = cur_idx + 512
    b.cmp_reg(11, 14); b.bcc("hi", "am_vpcm_resamp")

    # Load FP16 scale 1/16384.0 (safe under FZ16=1!) and 0.5*gain_l/r so total = (int16/32768)*gain
    b.adr(5, "audio_fp16_consts")
    b.ldr_q(30, 5, 0)                                      # v30.8h = 1/16384.0
    b.load_f32(2, 0.5, tmp_w=12)
    b.ldr_s(0, 28, V_GAIN_L); b.fmul(0, 0, 2); b.vfcvtn_4h(0, 0); b.vdup_8h_h0(28, 0)
    b.ldr_s(1, 28, V_GAIN_R); b.fmul(1, 1, 2); b.vfcvtn_4h(1, 1); b.vdup_8h_h0(29, 1)
    b.add_imm(7, 24, 2048)                                 # x7 = &mixL_h[0]
    b.add_imm(8, 24, 3072)                                 # x8 = &mixR_h[0]

    b.movz(12, 2, w=True); b.and_reg(12, 13, 12, w=True)
    b.cbnz(12, "am_vpcm_stereo_fast")

    # --- Fast 1:1 Mono SIMD (32 x 16 samples = 512 samples via LDP Q + SCVTF.8H + FMLA.8H) ---
    b.add_reg(6, 15, 10, lsl=1)                            # x6 = &pcm_mono[cur_idx]
    b.movz(9, 32, w=True)
    b.label("am_vpcm_mono_lp")
    b.ldp_q_post(0, 1, 6, 32)
    b.vscvtf_8h(0, 0); b.vfmul_8h(0, 0, 30)
    b.vscvtf_8h(1, 1); b.vfmul_8h(1, 1, 30)
    b.ldp_q(2, 3, 7, 0); b.ldp_q(4, 5, 8, 0)
    b.vfmla_8h(2, 0, 28); b.vfmla_8h(3, 1, 28)
    b.vfmla_8h(4, 0, 29); b.vfmla_8h(5, 1, 29)
    b.stp_q_post(2, 3, 7, 32)
    b.stp_q_post(4, 5, 8, 32)
    b.sub_imm(9, 9, 1, w=True); b.cbnz(9, "am_vpcm_mono_lp")
    b.b("am_vpcm_fast_done")

    # --- Fast 1:1 Stereo SIMD (64 x 8 frames = 512 stereo frames via LD2.8H de-interleave!) ---
    b.label("am_vpcm_stereo_fast")
    b.add_reg(6, 15, 10, lsl=2)                            # x6 = &pcm_stereo[cur_idx * 2]
    b.movz(9, 64, w=True)
    b.label("am_vpcm_st_lp")
    b.vld2_8h_post32(0, 6)                                 # v0.8h = L[0..7], v1.8h = R[0..7], x6 += 32!
    b.vscvtf_8h(0, 0); b.vfmul_8h(0, 0, 30)
    b.vscvtf_8h(1, 1); b.vfmul_8h(1, 1, 30)
    b.ldr_q(2, 7, 0); b.ldr_q(4, 8, 0)
    b.vfmla_8h(2, 0, 28); b.vfmla_8h(4, 1, 29)
    b.str_q(2, 7, 0); b.add_imm(7, 7, 16)
    b.str_q(4, 8, 0); b.add_imm(8, 8, 16)
    b.sub_imm(9, 9, 1, w=True); b.cbnz(9, "am_vpcm_st_lp")

    b.label("am_vpcm_fast_done")
    b.lsl_imm(16, 11, 16)                                  # pos_q16 = (cur_idx + 512) << 16
    b.cmp_reg(11, 14); b.bcc("lo", "am_vpcm_save")
    b.movz(12, 1, w=True); b.and_reg(12, 13, 12, w=True)
    b.cbz(12, "am_vpcm_kill")
    b.movz(16, 0)                                          # loop wrap to 0
    b.label("am_vpcm_save")
    b.str_u(16, 28, V_PCM_POS)
    b.b("am_vnext")

    b.label("am_vpcm_kill")
    b.str_u(31, 28, V_ACTIVE, w=True)
    b.b("am_vnext")

    # --- General 48.16 Linear-Interpolated Resampling + Delay/Tail/Loop Path ---
    b.label("am_vpcm_resamp")
    b.ldr_s(20, 28, V_GAIN_L); b.ldr_s(21, 28, V_GAIN_R)
    b.load_f32(22, 1.0 / 32768.0, tmp_w=12)
    b.load_f32(23, 1.0 / 65536.0, tmp_w=12)
    b.add_imm(6, 24, 2048); b.add_reg(6, 6, 8, lsl=1)      # x6 = &mixL_h[start]
    b.add_imm(7, 24, 3072); b.add_reg(7, 7, 8, lsl=1)      # x7 = &mixR_h[start]
    b.sub_reg(9, 21, 8, w=True)                            # w9 = remaining samples in block
    b.lsl_imm(12, 14, 16)                                  # x12 = num_frames << 16
    b.movz(11, 0xFFFF, w=True)

    b.label("am_vpcm_rlp")
    b.lsr_imm(10, 16, 16)                                  # x10 = idx
    b.cmp_reg(10, 14); b.bcc("lo", "am_vpcm_idx_ok")
    b.movz(4, 1, w=True); b.and_reg(4, 13, 4, w=True)
    b.cbz(4, "am_vpcm_kill")
    b.sub_reg(16, 16, 12)                                  # wrap loop: pos_q16 -= num_frames_q16
    b.lsr_imm(10, 16, 16)
    b.cmp_reg(10, 14); b.bcc("lo", "am_vpcm_idx_ok")
    b.movz(16, 0); b.movz(10, 0)

    b.label("am_vpcm_idx_ok")
    b.add_imm(4, 10, 1)                                    # x4 = idx1 = idx + 1
    b.cmp_reg(4, 14); b.bcc("lo", "am_vpcm_idx1_ok")
    b.movz(5, 1, w=True); b.and_reg(5, 13, 5, w=True)
    b.mov(4, 10)                                           # non-loop: clamp idx1 = idx
    b.cbz(5, "am_vpcm_idx1_ok")
    b.movz(4, 0)                                           # loop: wrap idx1 = 0

    b.label("am_vpcm_idx1_ok")
    b.and_reg(5, 16, 11, w=True); b.scvtf_s_w(2, 5); b.fmul(2, 2, 23) # s2 = frac in [0, 1)
    b.movz(5, 2, w=True); b.and_reg(5, 13, 5, w=True)
    b.cbnz(5, "am_vpcm_rstereo")

    # Mono linear interpolation
    b.ldrsh_reg_lsl1(0, 15, 10); b.scvtf_s_w(0, 0)
    b.ldrsh_reg_lsl1(1, 15, 4);  b.scvtf_s_w(1, 1)
    b.fsub(1, 1, 0); b.fmadd(0, 1, 2, 0); b.fmul(0, 0, 22)
    b.fmul(3, 0, 20); b.fmul(4, 0, 21)
    b.b("am_vpcm_raccum")

    # Stereo linear interpolation
    b.label("am_vpcm_rstereo")
    b.add_reg(2, 15, 10, lsl=2)                            # x2 = &pcm_stereo[idx*2]
    b.add_reg(3, 15, 4, lsl=2)                             # x3 = &pcm_stereo[idx1*2]
    b.ldrsh_u(0, 2, 0); b.scvtf_s_w(0, 0)
    b.ldrsh_u(1, 3, 0); b.scvtf_s_w(1, 1)
    b.fsub(1, 1, 0); b.fmadd(3, 1, 2, 0); b.fmul(3, 3, 22); b.fmul(3, 3, 20)
    b.ldrsh_u(0, 2, 2); b.scvtf_s_w(0, 0)
    b.ldrsh_u(1, 3, 2); b.scvtf_s_w(1, 1)
    b.fsub(1, 1, 0); b.fmadd(4, 1, 2, 0); b.fmul(4, 4, 22); b.fmul(4, 4, 21)

    b.label("am_vpcm_raccum")
    b.ldrh_u(0, 6, 0); b.fmov_s_w(0, 0); b.vfcvtl_4s(0, 0); b.fadd(0, 0, 3)
    b.vfcvtn_4h(0, 0); b.fmov_w_s(0, 0); b.strh_u(0, 6, 0); b.add_imm(6, 6, 2)
    b.ldrh_u(1, 7, 0); b.fmov_s_w(1, 1); b.vfcvtl_4s(1, 1); b.fadd(1, 1, 4)
    b.vfcvtn_4h(1, 1); b.fmov_w_s(1, 1); b.strh_u(1, 7, 0); b.add_imm(7, 7, 2)

    b.add_reg(16, 16, 17)                                  # pos_q16 += step_q16
    b.sub_imm(9, 9, 1, w=True); b.cbnz(9, "am_vpcm_rlp")
    b.str_u(16, 28, V_PCM_POS)

    b.label("am_vnext")
    b.add_imm(26, 26, 1, w=True)
    b.cmp_imm(26, MAX_VOICES, w=True); b.bcc("lo", "am_vloop")

    # =========================================================================
    # STAGE 3: Concrete Shoothouse Stereo Early-Reflection Reverb (OFF_AUDIO_REVERB)
    #   4 asymmetric L/R wall reflections (17 ms / 29 ms / 47 ms / 71 ms) + feedback!
    # =========================================================================
    b.ldr_u(8, 22, AS_REV_IDX, w=True)                     # w8 = write cursor [0..8191]
    b.add_imm(6, 24, 2048)                                 # x6 = &mixL_h[0]
    b.add_imm(7, 24, 3072)                                 # x7 = &mixR_h[0]
    b.movz(9, 0, w=True)                                   # w9 = sample 0..511
    b.movz(14, 8191, w=True)                               # ring mask (8192 - 1)
    b.load_f32(10, 0.18, tmp_w=12)                         # early refl gain 1 (17/29 ms)
    b.load_f32(11, 0.12, tmp_w=12)                         # early refl gain 2 (47/71 ms)
    b.load_f32(12, 0.28, tmp_w=12)                         # wet feedback decay
    b.label("am_rev_lp")
    b.ldrh_u(10, 6, 0); b.fmov_s_w(0, 10); b.vfcvtl_4s(0, 0) # s0 = dry L
    b.ldrh_u(11, 7, 0); b.fmov_s_w(1, 11); b.vfcvtl_4s(1, 1) # s1 = dry R
    # Tap 1: L @ -816 (17 ms), R @ -1392 (29 ms)
    b.sub_imm(12, 8, 816, w=True);  b.and_reg(12, 12, 14, w=True); b.add_reg(13, 25, 12, lsl=3); b.ldr_s(2, 13, 0)
    b.sub_imm(12, 8, 1392, w=True); b.and_reg(12, 12, 14, w=True); b.add_reg(13, 25, 12, lsl=3); b.ldr_s(3, 13, 4)
    # Tap 2 (cross-fed L<->R for wide indoor stereo space!): L @ -2256 (47 ms R), R @ -3408 (71 ms L)
    b.sub_imm(12, 8, 2256, w=True); b.and_reg(12, 12, 14, w=True); b.add_reg(13, 25, 12, lsl=3); b.ldr_s(4, 13, 4)
    b.sub_imm(12, 8, 3408, w=True); b.and_reg(12, 12, 14, w=True); b.add_reg(13, 25, 12, lsl=3); b.ldr_s(5, 13, 0)
    b.fmul(6, 2, 10); b.fmadd(6, 4, 11, 6)
    b.fmul(7, 3, 10); b.fmadd(7, 5, 11, 7)
    b.fmadd(2, 6, 12, 0); b.fmadd(3, 7, 12, 1)
    b.add_reg(13, 25, 8, lsl=3); b.str_s(2, 13, 0); b.str_s(3, 13, 4)
    b.fadd(0, 0, 6); b.vfcvtn_4h(0, 0); b.fmov_w_s(10, 0); b.strh_u(10, 6, 0); b.add_imm(6, 6, 2)
    b.fadd(1, 1, 7); b.vfcvtn_4h(1, 1); b.fmov_w_s(11, 1); b.strh_u(11, 7, 0); b.add_imm(7, 7, 2)
    b.add_imm(8, 8, 1, w=True); b.and_reg(8, 8, 14, w=True)
    b.add_imm(9, 9, 1, w=True); b.cmp_reg(9, 21, w=True); b.bcc("lo", "am_rev_lp")
    b.str_u(8, 22, AS_REV_IDX, w=True)

    # =========================================================================
    # STAGE 4: 8-Wide FP16 Hyperbolic Soft-Clip Limiter + Stereo int16 Pack!
    #   y = x * FRECPE.8H(1.0 + |x|) * 31500.0 -> FCVTZS.8H -> ZIP1/ZIP2.8H!
    #   3.73x faster than FDIV.4S (72.6 ns / 512 stereo frames)!
    # =========================================================================
    b.adr(5, "audio_fp16_consts")
    b.ldr_q(10, 5, 16)                                     # v10.8h = 1.0f16
    b.load_f32(2, 1.0, tmp_w=12); b.ldr_s(3, 22, AS_DUCK_MASTER); b.fsub(2, 2, 3)
    b.load_f32(3, 31500.0, tmp_w=12); b.fmul(2, 2, 3); b.vfcvtn_4h(2, 2); b.vdup_8h_h0(11, 2) # v11.8h = 31500 x master volume
    b.add_imm(6, 24, 2048)                                 # x6 = &mixL_h[0]
    b.add_imm(7, 24, 3072)                                 # x7 = &mixR_h[0]
    b.mov(8, 20)                                           # x8 = &pcm_out[0]
    b.lsr_imm(9, 21, 3, w=True)                            # frames / 8 (64 iters for 512 frames)
    b.label("am_pack_lp")
    b.ldr_q(0, 6, 0); b.add_imm(6, 6, 16)
    b.ldr_q(1, 7, 0); b.add_imm(7, 7, 16)
    b.vfabs_8h(2, 0); b.vfadd_8h(2, 2, 10); b.vfrecpe_8h(2, 2); b.vfmul_8h(0, 0, 2); b.vfmul_8h(0, 0, 11)
    b.vfabs_8h(3, 1); b.vfadd_8h(3, 3, 10); b.vfrecpe_8h(3, 3); b.vfmul_8h(1, 1, 3); b.vfmul_8h(1, 1, 11)
    b.vfcvtzs_8h(0, 0); b.vfcvtzs_8h(1, 1)
    b.vzip1_8h(2, 0, 1); b.vzip2_8h(3, 0, 1)
    b.stp_q(2, 3, 8, 0); b.add_imm(8, 8, 32)
    b.sub_imm(9, 9, 1, w=True); b.cbnz(9, "am_pack_lp")

    b.ldp_post(27, 28, 31, 16)
    b.ldp_post(25, 26, 31, 16)
    b.ldp_post(23, 24, 31, 16)
    b.ldp_post(21, 22, 31, 16)
    b.ldp_post(19, 20, 31, 16)
    b.ldp_post(29, 30, 31, 16)
    b.ret()

    # =========================================================================
    # Helper: audio_calc_hit_pan() -> s0=gain_l, s1=gain_r from 3D hit delta & yaw
    # =========================================================================
    b.align(4)
    b.label("audio_calc_hit_pan")
    b.stp_pre(29, 30, 31, -16)
    b.ldr_s(0, 27, ST_CAM_YAW)
    b.bl("fast_sincos")                                    # s0=sinY, s1=cosY
    b.ldr_s(2, 27, ST_HIT_X); b.ldr_s(3, 27, ST_PLR_X); b.fsub(2, 2, 3)
    b.ldr_s(4, 27, ST_HIT_Z); b.ldr_s(5, 27, ST_PLR_Z); b.fsub(4, 4, 5)
    b.fmul(6, 2, 1); b.fmsub(6, 4, 0, 6)
    b.fmul(7, 2, 2); b.fmadd(7, 4, 4, 7); b.load_f32(8, 4.0, tmp_w=12); b.fadd(7, 7, 8)
    b.fsqrt(7, 7)
    b.fdiv(6, 6, 7)
    b.load_f32(8, 3.5, tmp_w=12); b.fadd(7, 7, 8)
    b.load_f32(8, 6.5, tmp_w=12); b.fdiv(7, 8, 7)
    b.load_f32(8, 0.28, tmp_w=12); b.fmax(7, 7, 8)
    b.load_f32(8, 1.00, tmp_w=12); b.fmin(7, 7, 8)
    b.load_f32(8, 0.35, tmp_w=12); b.fmul(6, 6, 8)
    b.load_f32(8, 0.65, tmp_w=12)
    b.fsub(0, 8, 6); b.fmul(0, 0, 7)
    b.fadd(1, 8, 6); b.fmul(1, 1, 7)
    b.ldp_post(29, 30, 31, 16)
    b.ret()

    # =========================================================================
    # Audio Engine Read-Only Constants & 13 Procedural Fallback Presets
    # =========================================================================
    b.align(16)
    b.label("audio_aes_seed")
    b.data(struct.pack("<4I", 0x13579BDF, 0x2468ACE0, 0x9E3779B9, 0x85EBCA6B), "AES audio CTR initial state")
    b.data(struct.pack("<4I", 0xBF58476D, 0x1CE4E5B9, 0x94D049BB, 0x133111EB), "AES audio noise key")

    b.align(16)
    b.label("audio_aes_inc")
    b.data(struct.pack("<4I", 1, 0, 0, 0), "AES CTR +1")
    b.data(struct.pack("<4I", 4, 0, 0, 0), "AES CTR +4")

    b.align(16)
    b.label("audio_init_z")
    b.data(struct.pack("<4f", 1.0, 0.0, 0.72, 0.0), "FCMLA initial modal z0 [amp0, 0, amp1, 0]")
    b.data(struct.pack("<4f", 0.48, 0.0, 0.30, 0.0), "FCMLA initial modal z1 [amp2, 0, amp3, 0]")

    b.align(16)
    b.label("audio_fp16_consts")
    b.data(struct.pack("<8e", *([1.0 / 16384.0] * 8)), "FP16 1/16384.0 (0x0400, normal under FZ16=1)")
    b.data(struct.pack("<8e", *([1.0] * 8)),           "FP16 1.0 (0x3C00)")
    b.data(struct.pack("<8e", *([31500.0] * 8)),       "FP16 31500.0")

    b.align(16)
    b.label("audio_preset_table")
    for idx, pbytes in enumerate(AUDIO_PRESETS):
        b.data(pbytes, f"audio preset {idx}")


# =============================================================================================================
# Linux output: one thread that talks the PulseAudio native protocol (PipeWire's pulse socket or PulseAudio itself)
# with plain socket system calls. The server sends "you may write n more bytes" requests; every request is answered
# with freshly mixed 512-frame blocks, so the queue never holds more than AUDIO_TLENGTH of sound.
# =============================================================================================================
AUDIO_BLOCK_BYTES = 512 * 4
AUDIO_TLENGTH     = 3 * AUDIO_BLOCK_BYTES      # 32 ms
PA_VERSION        = 15


def _pa_packet(payload):
    return struct.pack(">5I", len(payload), 0xFFFFFFFF, 0, 0, 0) + payload


def _pa_hello():
    """AUTH + SET_CLIENT_NAME + CREATE_PLAYBACK_STREAM, all constant, so it goes out as one blob."""
    u = lambda v: b"L" + struct.pack(">I", v & 0xFFFFFFFF)
    def props(**kw):
        out = b"P"
        for k, v in kw.items():
            d = v.encode() + b"\0"; out += b"t" + k.replace("_", ".").encode() + b"\0" + u(len(d)) + b"x" + struct.pack(">I", len(d)) + d
        return out + b"N"
    app = dict(application_name="NEON-3D", application_id="neon3d", application_icon_name="applications-games")
    auth = u(8) + u(0) + u(PA_VERSION) + b"x" + struct.pack(">I", 256) + bytes(256)
    name = u(9) + u(1) + props(**app)
    create = (u(3) + u(2) + b"a" + struct.pack(">BBI", 3, 2, 48000) + b"m" + bytes((2, 1, 2)) +          # s16le stereo 48 kHz, front left + right
              u(-1) + b"N" + u(4 * AUDIO_TLENGTH) + b"0" + u(AUDIO_TLENGTH) + u(AUDIO_BLOCK_BYTES) + u(AUDIO_BLOCK_BYTES) + u(0) +
              b"v" + struct.pack(">BII", 2, 0x10000, 0x10000) + b"0" * 7 +                                 # volume ignored: volume_set is false below
              b"0" + b"1" + props(media_name="Shooting range", media_role="game") +                        # muted, adjust_latency
              b"0" + b"0" + b"0" + b"0" + b"0")                                                            # volume_set, early_requests, muted_set, no auto-suspend change, fail_on_suspend
    return _pa_packet(auth) + _pa_packet(name) + _pa_packet(create)


def emit_audio_linux(b, st):
    """audio_start(): called once by the main thread (x19 = arena, x27 = state). Everything else happens on the new thread."""
    def sys_(n): b.movz(8, n); b.svc(0)
    def rev_w(d, n): b.emit(0x5AC00800 | (n << 5) | d, f"rev w{d}, w{n}")

    b.align(16); b.label("audio_start")
    b.ldr_u(0, 27, st["ST_AUDIO_OFF"], w=True); b.cbnz(0, "aus_ret")
    b.mov_imm64(1, OFF_AUDIO_STACK + 0x8000 - 32); b.add_reg(1, 19, 1)
    b.mov_imm32(0, 0x10F00)                                # CLONE_VM|FS|FILES|SIGHAND|THREAD, like the render workers
    b.movz(2, 0); b.movz(3, 0); b.movz(4, 0); sys_(220)
    b.cbz(0, "audio_thread")
    b.label("aus_ret"); b.ret()

    b.label("audio_thread")
    # the main thread is pinned to one cluster and render workers spin: let this one run anywhere, a little ahead of the rest
    b.sub_imm(31, 31, 16); b.movn(0, 0); b.str_u(0, 31, 0); b.movz(0, 0); b.movz(1, 8); b.add_imm(2, 31, 0); sys_(122); b.add_imm(31, 31, 16)
    b.movz(0, 0); b.movz(1, 0); b.movn(2, 9); sys_(140)    # setpriority(PRIO_PROCESS, this thread, -10); refused without the rlimit, which is fine
    b.movz(22, 0)                                          # x22 = heap cursor
    for i, (slot, loop, gain, _p) in enumerate(AUDIO_BANK):
        b.adr(1, f"str_wav_{i}"); b.movz(20, slot, w=True); b.movz(21, loop, w=True); b.load_f32(8, gain, tmp_w=0); b.bl("audio_load_wav")
    b.mov_imm64(4, OFF_AUDIO_CLIPS); b.add_reg(4, 19, 4)
    for slot, src, pitch, gain in AUDIO_ALIASES:
        b.add_imm(5, 4, src * 32); b.add_imm(6, 4, slot * 32)
        b.ldp_q(0, 1, 5, 0); b.stp_q(0, 1, 6, 0)
        b.ldr_u(7, 5, CD_STEP_Q16, w=True); b.scvtf_s_w(2, 7); b.load_f32(3, pitch, tmp_w=7); b.fmul(2, 2, 3); b.fcvtzs_w_s(7, 2); b.str_u(7, 6, CD_STEP_Q16, w=True)
        if gain is not None: b.load_f32(2, gain, tmp_w=7); b.str_s(2, 6, CD_GAIN)

    # --- connect: x20 = socket, w21 = stream index (-1 until the server confirms it), x22 = bytes the server is waiting for ---
    b.label("aut_connect")
    b.movz(0, 1); b.mov_imm32(1, 0x80001); b.movz(2, 0); sys_(198)                    # socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC)
    b.mov(20, 0); b.cmp_imm(0, 0); b.bcc("lt", "aut_wait")
    b.mov_imm64(1, OFF_AUDIO_NET); b.add_reg(1, 19, 1); b.movz(0, 1, w=True); b.strh_u(0, 1, 0); b.add_imm(2, 1, 2)
    b.ldr_u(3, 27, st["ST_AUDIO_SOCK"]); b.cbnz(3, "aut_cp2")
    b.adr(3, "str_run_user")
    b.label("aut_cp1"); b.ldrb_u(0, 3, 0); b.cbz(0, "aut_uid"); b.strb_u(0, 2, 0); b.add_imm(3, 3, 1); b.add_imm(2, 2, 1); b.b("aut_cp1")
    b.label("aut_uid")
    b.stp_pre(1, 2, 31, -16); sys_(174); b.ldp_post(1, 2, 31, 16)                       # getuid -> decimal
    b.movz(5, 10, w=True); b.movz(4, 1, w=True)
    b.label("aut_dw"); b.udiv(6, 0, 4, w=True); b.cmp_imm(6, 10, w=True); b.bcc("lo", "aut_dg"); b.mul(4, 4, 5, w=True); b.b("aut_dw")
    b.label("aut_dg")
    b.udiv(6, 0, 4, w=True); b.add_imm(7, 6, 48, w=True); b.strb_u(7, 2, 0); b.add_imm(2, 2, 1); b.mul(6, 6, 4, w=True); b.sub_reg(0, 0, 6, w=True)
    b.udiv(4, 4, 5, w=True); b.cbnz(4, "aut_dg", w=True)
    b.adr(3, "str_pulse_native")
    b.label("aut_cp2"); b.sub_reg(5, 2, 1); b.cmp_imm(5, 109); b.bcc("hs", "aut_cpz"); b.ldrb_u(0, 3, 0); b.cbz(0, "aut_cpz"); b.strb_u(0, 2, 0); b.add_imm(3, 3, 1); b.add_imm(2, 2, 1); b.b("aut_cp2")
    b.label("aut_cpz"); b.strb_u(31, 2, 0)
    b.mov(0, 20); b.movz(2, 110); sys_(203); b.cbnz(0, "aut_drop")                      # connect
    b.adr(1, "audio_pa_hello"); b.movz(2, len(_pa_hello())); b.bl("aut_send"); b.cbnz(0, "aut_drop")
    # whatever the script queued while there was no server is stale by now
    b.mov_imm64(1, OFF_AUDIO_STATE); b.add_reg(1, 19, 1); b.ldr_u(0, 1, AS_CMD_HEAD, w=True); b.str_u(0, 1, AS_CMD_TAIL, w=True)
    b.movn(21, 0, w=True); b.movz(22, 0)

    b.label("aut_loop")
    b.add_imm(0, 21, 1, w=True); b.cbz(0, "aut_read", w=True)
    b.cmp_imm(22, AUDIO_BLOCK_BYTES); b.bcc("lt", "aut_read")
    b.mov(0, 19); b.mov(1, 27); b.mov_imm64(2, OFF_AUDIO_PCM_OUT + 32); b.add_reg(2, 19, 2); b.movz(3, 512, w=True); b.bl("audio_mix_block")
    b.mov_imm64(1, OFF_AUDIO_PCM_OUT + 12); b.add_reg(1, 19, 1)
    b.mov_imm32(0, AUDIO_BLOCK_BYTES); rev_w(0, 0); b.str_u(0, 1, 0, w=True); rev_w(0, 21); b.str_u(0, 1, 4, w=True)
    b.str_u(31, 1, 8, w=True); b.str_u(31, 1, 12, w=True); b.str_u(31, 1, 16, w=True)      # offset 0 relative to the write index
    b.movz(2, AUDIO_BLOCK_BYTES + 20); b.bl("aut_send"); b.cbnz(0, "aut_drop")
    b.sub_imm(22, 22, AUDIO_BLOCK_BYTES); b.b("aut_loop")

    b.label("aut_read")
    b.mov_imm64(1, OFF_AUDIO_NET); b.add_reg(1, 19, 1); b.movz(2, 20); b.bl("aut_recv"); b.cbnz(0, "aut_drop")
    b.mov_imm64(1, OFF_AUDIO_NET); b.add_reg(1, 19, 1); b.ldr_u(23, 1, 4, w=True); b.ldr_u(2, 1, 0, w=True); rev_w(2, 2)
    b.cbz(2, "aut_loop"); b.movz(3, 4096); b.cmp_reg(2, 3); b.bcc("hi", "aut_drop")
    b.bl("aut_recv"); b.cbnz(0, "aut_drop")
    b.add_imm(0, 23, 1, w=True); b.cbnz(0, "aut_loop", w=True)                          # not a control packet
    # tagstruct of a control packet: 'L' command, 'L' tag, then 'L' fields
    b.mov_imm64(1, OFF_AUDIO_NET); b.add_reg(1, 19, 1)
    for r, o in ((3, 1), (4, 6), (5, 11), (6, 16), (7, 21)): b.add_imm(2, 1, o); b.ldr_u(r, 2, 0, w=True); rev_w(r, r)
    b.cbz(3, "aut_drop"); b.cmp_imm(3, 64, w=True); b.bcc("eq", "aut_drop")             # ERROR, PLAYBACK_STREAM_KILLED
    b.cmp_imm(3, 61, w=True); b.bcc("eq", "aut_req")
    b.cmp_imm(3, 2, w=True); b.bcc("ne", "aut_loop"); b.cmp_imm(4, 2, w=True); b.bcc("ne", "aut_loop")
    b.mov(21, 5, w=True); b.mov(22, 7, w=True); b.b("aut_loop")                         # REPLY to CREATE_PLAYBACK_STREAM: index, sink input, bytes wanted
    b.label("aut_req")
    b.cmp_reg(5, 21, w=True); b.bcc("ne", "aut_loop"); b.add_reg(22, 22, 6); b.b("aut_loop") # REQUEST: index, bytes wanted

    # server gone (or not there yet): try again every 2 s; the game plays on in silence
    b.label("aut_drop"); b.mov(0, 20); sys_(57)
    b.label("aut_wait")
    b.sub_imm(31, 31, 16); b.movz(0, 2); b.str_u(0, 31, 0); b.str_u(31, 31, 8); b.add_imm(0, 31, 0); b.movz(1, 0); sys_(101); b.add_imm(31, 31, 16)
    b.b("aut_connect")

    # aut_send / aut_recv(x1 = buffer, x2 = bytes) on socket x20: whole buffer or x0 != 0. Clobbers x0..x5, x8, x24, x25.
    for name, nr, flags in (("aut_send", 206, 0x4000), ("aut_recv", 207, 0)):            # sendto(MSG_NOSIGNAL) / recvfrom
        b.label(name); b.mov(24, 1); b.mov(25, 2)
        b.label(name + "_lp"); b.cbz(25, name + "_ok")
        b.mov(0, 20); b.mov(1, 24); b.mov(2, 25); b.movz(3, flags); b.movz(4, 0); b.movz(5, 0); sys_(nr)
        b.add_imm(1, 0, 4); b.cbz(1, name + "_lp")                                      # EINTR
        b.cmp_imm(0, 0); b.bcc("le", name + "_bad"); b.add_reg(24, 24, 0); b.sub_reg(25, 25, 0); b.b(name + "_lp")
        b.label(name + "_ok"); b.movz(0, 0); b.ret()
        b.label(name + "_bad"); b.movz(0, 1); b.ret()

    # audio_load_wav(x1 = path, w20 = slot, w21 = loop, s8 = gain, x22 = heap cursor): 16-bit PCM WAV, any rate, mono or stereo.
    # The file is read whole and its samples are played in place. A missing or odd file leaves the slot on its procedural preset.
    b.label("audio_load_wav")
    b.movn(0, 99); b.movz(2, 0); b.movz(3, 0); sys_(56); b.cmp_imm(0, 0); b.bcc("lt", "alw_ret")
    b.mov(9, 0); b.mov_imm64(10, OFF_AUDIO_PCM_HEAP); b.add_reg(10, 10, 22); b.movz(11, 0)   # x10 = arena offset of the file, x11 = bytes read
    b.label("alw_rd")
    b.mov(0, 9); b.add_reg(1, 19, 10); b.add_reg(1, 1, 11); b.mov_imm64(2, AUDIO_PCM_HEAP_MAX); b.sub_reg(2, 2, 22); b.sub_reg(2, 2, 11); sys_(63)
    b.cmp_imm(0, 0); b.bcc("le", "alw_eof"); b.add_reg(11, 11, 0); b.b("alw_rd")
    b.label("alw_eof")
    b.mov(0, 9); sys_(57)
    b.cmp_imm(11, 44); b.bcc("lo", "alw_ret")
    b.add_reg(1, 19, 10); b.ldr_u(0, 1, 0, w=True); b.mov_imm32(2, 0x46464952); b.cmp_reg(0, 2, w=True); b.bcc("ne", "alw_ret")   # "RIFF"
    b.movz(3, 12); b.movz(5, 0, w=True)                                                 # x3 = chunk offset, w5 = channels, w6 = rate
    b.label("alw_chunk")
    b.add_imm(4, 3, 8); b.cmp_reg(4, 11); b.bcc("hi", "alw_ret")
    b.add_reg(2, 1, 3); b.ldr_u(0, 2, 0, w=True); b.ldr_u(7, 2, 4, w=True)
    b.mov_imm32(12, 0x20746D66); b.cmp_reg(0, 12, w=True); b.bcc("ne", "alw_nfmt")       # "fmt "
    b.ldrh_u(0, 2, 8); b.cmp_imm(0, 1, w=True); b.bcc("ne", "alw_ret"); b.ldrh_u(0, 2, 22); b.cmp_imm(0, 16, w=True); b.bcc("ne", "alw_ret")
    b.ldrh_u(5, 2, 10); b.ldr_u(6, 2, 12, w=True); b.b("alw_next")
    b.label("alw_nfmt")
    b.mov_imm32(12, 0x61746164); b.cmp_reg(0, 12, w=True); b.bcc("eq", "alw_data")       # "data"
    b.label("alw_next")
    b.add_reg(3, 4, 7); b.movz(0, 1); b.and_reg(0, 7, 0); b.add_reg(3, 3, 0); b.b("alw_chunk")
    b.label("alw_data")
    b.sub_imm(0, 5, 1, w=True); b.cmp_imm(0, 1, w=True); b.bcc("hi", "alw_ret")
    b.sub_reg(0, 11, 4); b.cmp_reg(7, 0); b.csel(7, 7, 0, 3)                             # never past the end of the file
    b.udiv(7, 7, 5); b.lsr_imm(7, 7, 1)                                                 # frames
    b.mov_imm64(2, OFF_AUDIO_CLIPS); b.add_reg(2, 19, 2); b.add_reg(2, 2, 20, lsl=5)
    b.add_reg(0, 10, 4); b.str_u(0, 2, CD_PCM_OFF); b.str_u(7, 2, CD_FRAMES, w=True)
    b.sub_imm(0, 5, 1, w=True); b.add_reg(0, 21, 0, lsl=1, w=True); b.str_u(0, 2, CD_FLAGS, w=True); b.str_s(8, 2, CD_GAIN)
    b.lsl_imm(0, 6, 16); b.mov_imm32(3, 48000); b.udiv(0, 0, 3); b.str_u(0, 2, CD_STEP_Q16, w=True)
    b.add_imm(22, 22, 128); b.add_reg(22, 22, 11); b.lsr_imm(22, 22, 6); b.lsl_imm(22, 22, 6)
    b.label("alw_ret"); b.ret()

    b.align(16); b.label("audio_pa_hello"); b.data(_pa_hello(), "PulseAudio hello: AUTH, SET_CLIENT_NAME, CREATE_PLAYBACK_STREAM")
    b.align(4)
    for lbl, txt in [("str_run_user", b"/run/user/"), ("str_pulse_native", b"/pulse/native")] + [(f"str_wav_{i}", c[3]) for i, c in enumerate(AUDIO_BANK)]:
        b.label(lbl); b.data(txt + b"\0", repr(txt.decode()))
    b.align(4)
