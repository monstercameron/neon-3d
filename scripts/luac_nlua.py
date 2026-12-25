#!/usr/bin/env python3
"""
luac_nlua.py — Optimizing Lua-to-.nlua Register Bytecode Compiler for neon-3d's AArch64 Lua JIT & VM.

Optimizations:
  1. Direct-operand expression codegen (uses local variable registers directly — eliminates 70-85% of MOVs!)
  2. Compile-time constant folding (unary negation, arithmetic on literals)
  3. Super-opcodes: OP_FMADD (a += b*c), OP_FMSUB (a -= b*c), OP_FORLOOP (1-op numeric loop!)
  4. Basic-block-safe peephole optimizer (FMA fusion, MOV retargeting, self-MOV elimination)
     with exact jump & call PC remapping.

Usage:
  python3 scripts/luac_nlua.py scripts/range_game.lua assets/range_game.nlua
"""
import re, struct, sys

# --- Opcode Definitions (must match scripts/emit_lua_vm.py 1-to-1!) ---
OP_NOP     = 0x00
OP_LOADK   = 0x01  # A, Bx     : R[A] = K[Bx]
OP_MOV     = 0x02  # A, B      : R[A] = R[B]
OP_GETG    = 0x03  # A, Bx     : R[A] = G[Bx]
OP_SETG    = 0x04  # A, Bx     : G[Bx] = R[A]
OP_GETARR  = 0x05  # A, B, C   : R[A] = ARR[C*256 + (int(R[B]) & 255)]
OP_SETARR  = 0x06  # A, B, C   : ARR[C*256 + (int(R[A]) & 255)] = R[B]
OP_ADD     = 0x07  # A, B, C   : R[A] = R[B] + R[C]
OP_SUB     = 0x08  # A, B, C   : R[A] = R[B] - R[C]
OP_MUL     = 0x09  # A, B, C   : R[A] = R[B] * R[C]
OP_DIV     = 0x0A  # A, B, C   : R[A] = R[B] / R[C]
OP_MOD     = 0x0B  # A, B, C   : R[A] = R[B] % R[C]
OP_NEG     = 0x0C  # A, B      : R[A] = -R[B]
OP_NOT     = 0x0D  # A, B      : R[A] = (R[B] == 0) ? 1 : 0
OP_EQ      = 0x0E  # A, B, C   : R[A] = (R[B] == R[C])
OP_NE      = 0x0F  # A, B, C   : R[A] = (R[B] != R[C])
OP_LT      = 0x10  # A, B, C   : R[A] = (R[B] <  R[C])
OP_LE      = 0x11  # A, B, C   : R[A] = (R[B] <= R[C])
OP_JMP     = 0x12  # _, sBx    : pc += sBx
OP_JZ      = 0x13  # A, sBx    : if R[A] == 0: pc += sBx
OP_JNZ     = 0x14  # A, sBx    : if R[A] != 0: pc += sBx
OP_CALL    = 0x15  # A, Bx     : call pc=Bx with frame base += A
OP_RET     = 0x16  # A         : return R[A]
OP_MATH    = 0x17  # A, B, C   : 0=sin, 1=cos, 2=sqrt, 3=abs, 4=floor, 5=min(B,B+1), 6=max(B,B+1), 7=random
OP_SYS     = 0x18  # A, B, C   : Native API call B with args/rets at R[A..]
OP_FMADD   = 0x19  # A, B, C   : R[A] = R[B] * R[C] + R[A]  (1 hardware FMADD!)
OP_FMSUB   = 0x1A  # A, B, C   : R[A] = R[A] - R[B] * R[C]  (1 hardware FMSUB!)
OP_FORLOOP = 0x1B  # A, sBx    : R[A] += R[A+2]; if R[A] <= R[A+1]: pc += sBx (3 native insns!)

MATH_FUNCS = {
    "math.sin":    (0, 1),
    "math.cos":    (1, 1),
    "math.sqrt":   (2, 1),
    "math.abs":    (3, 1),
    "math.floor":  (4, 1),
    "math.min":    (5, 2),
    "math.max":    (6, 2),
    "math.random": (7, 0),
}

SYS_APIS = {
    "ecs.count":          (0,  0, 1),
    "ecs.get_mask":       (1,  1, 1),
    "ecs.get_flags":      (2,  1, 1),
    "ecs.get_pos":        (3,  1, 3),
    "ecs.set_pos":        (4,  4, 0),
    "ecs.get_vel":        (5,  1, 3),
    "ecs.set_vel":        (6,  4, 0),
    "ecs.get_angvel":     (7,  1, 3),
    "ecs.set_angvel":     (8,  4, 0),
    "ecs.set_rot_y":      (9,  2, 0),
    "ecs.reset_entity":   (10, 1, 0),
    "ecs.reset_all":      (11, 0, 0),
    "phys.apply_impulse": (12, 7, 0),
    "phys.explode":       (13, 5, 0),   # x,y,z, radius, blast impulse per area at the centre (Pa s)
    "phys.shock":         (58, 7, 0),   # x,y,z, reach, strength, r0, r1: blast impulse for bodies the front passes between r0 and r1
    "phys.set_gravity":   (14, 1, 0),
    "phys.raycast":       (15, 1, 5),
    "fps.get_pos":        (16, 0, 3),
    "fps.set_pos":        (17, 3, 0),
    "fps.get_look":       (18, 0, 2),
    "fps.set_look":       (19, 2, 0),
    "fps.set_recoil":     (20, 1, 0),
    "fps.trigger_muzzle": (21, 1, 0),
    "fps.jump":           (22, 1, 0),
    "fps.is_key_down":    (23, 1, 1),
    "light.set_pos":      (24, 5, 0),
    "light.set_color":    (25, 4, 0),
    "light.spark":        (26, 4, 0),
    "hud.set_score":      (27, 2, 0),
    "hud.set_mode":       (28, 1, 0),
    "fps.set_clip":       (29, 1, 0),
    "fps.play_action":    (30, 2, 0),
    "fps.is_grounded":    (31, 0, 1),
    "fps.move_collide":   (32, 4, 0),
    "fps.get_action":     (33, 0, 1),
    # --- Showcase range APIs ---
    "ecs.set_pose":       (34, 8, 0),   # eid, x,y,z, qx,qy,qz,qw   kinematic pose (exact motion vectors)
    "ecs.warp":           (35, 4, 0),   # eid, x,y,z                teleport without a motion streak
    "ecs.set_body":       (36, 3, 0),   # eid, flag, inv_mass       0 static, 1 dynamic, 3 kinematic
    "ecs.get_quat":       (37, 1, 4),   # eid -> qx,qy,qz,qw
    "ecs.set_mask":       (38, 2, 0),   # eid, component mask
    "phys.impact":        (39, 1, 2),   # eid -> peak closing speed since last step (m/s), other eid (-1 floor)
    "phys.ray":           (40, 6, 7),   # ox,oy,oz, dx,dy,dz -> eid, x,y,z, nx,ny,nz (exact OBB / cylinder)
    "fx.add":             (41, 12, 0),  # kind, x0,y0,z0, x1,y1,z1, radius, r,g,b, alpha
    "fx.decal":           (42, 11, 0),  # x,y,z, nx,ny,nz, radius, r,g,b, alpha
    "fx.mark":            (66, 12, 0),  # x,y,z, nx,ny,nz, radius, tx,ty,tz (tangent), tile, opacity: bullet mark with relief (scripts/decal_assets.py)
    "hud.set_stats":      (43, 3, 0),   # seconds, magazine, reserve
    "light.count":        (44, 1, 0),   # active light slots (max 16)
    "ecs.get_half":       (45, 1, 3),   # eid -> hx,hy,hz
    "hud.hit":            (46, 2, 0),   # seconds, kind (1 hit, 2 destroyed) crosshair feedback
    "ecs.set_quat":       (47, 5, 0),   # eid, qx,qy,qz,qw
    "fps.get_forward":    (48, 0, 3),   # unit view direction
    "phys.set_surface":   (49, 4, 0),   # eid, vx,vy,vz conveyor-style surface velocity on a static body
    "hud.set_reload":     (50, 1, 0),   # reload progress 0..1 (0 hides the ring)
    "ecs.zero":           (51, 1, 0),   # eid: clear linear + angular velocity
    "fps.set_viewmodel":  (52, 6, 0),   # x,y,z, pitch,yaw,roll    gun + arms overlay (ADS, sway, recoil)
    "fps.set_zoom":       (53, 1, 0),   # focal multiplier (1 = hip)
    "hud.crosshair":      (54, 2, 0),   # opacity 0..1, gap px at 720p
    "ecs.get_material":   (57, 1, 4),   # eid -> mass kg, friction, bullet absorption 0..1, hardness 0..1
    "fps.set_dof":        (56, 2, 0),   # focus distance (m), amount 0..1 (0 = off): soft rear sight and hands, slight falloff in the world
    "light.beam":         (55, 10, 0),  # slot, x,y,z, reach (0 = off), r,g,b, cone cosine (<= 0 glows all round, > 0 shines down and casts shafts), tube half length (z)
    "audio.play":         (59, 4, 0),   # clip, gain left, gain right, pitch
    "audio.play_3d":      (60, 6, 0),   # clip, x,y,z, volume, pitch (panned and attenuated from the player)
    "cloth.shoot":        (62, 7, 2),   # x,y,z, dx,dy,dz (segment), speed given to the cloth m/s -> banner hit (-1 none), share of the segment 0..1; leaves a hole
    "cloth.push":         (63, 8, 0),   # x,y,z, radius, vx,vy,vz, outward speed: moves whatever cloth is inside the radius
    "cloth.wind":         (64, 2, 0),   # draught in the hall, x and z in m/s (gusts and eddies are added)
    "cloth.mend":         (65, 0, 0),   # closes every bullet hole
    "audio.mode":         (61, 3, 0),   # script owns the cues (1/0), master volume, music volume
}

def enc_abc(op, a, b=0, c=0):
    assert 0 <= op <= 255 and 0 <= a <= 255 and 0 <= b <= 255 and 0 <= c <= 255, (op, a, b, c)
    return (op & 0xFF) | ((a & 0xFF) << 8) | ((b & 0xFF) << 16) | ((c & 0xFF) << 24)

def enc_abx(op, a, bx):
    assert 0 <= op <= 255 and 0 <= a <= 255 and -32768 <= bx <= 65535, (op, a, bx)
    return (op & 0xFF) | ((a & 0xFF) << 8) | ((bx & 0xFFFF) << 16)

def dec_sbx(w):
    v = (w >> 16) & 0xFFFF
    return v - 65536 if v >= 32768 else v

KEYWORDS = {
    "local", "function", "end", "if", "then", "elseif", "else",
    "while", "do", "for", "return", "and", "or", "not", "true", "false", "nil", "break",
}
TOKEN_RE = re.compile(r"""
    (?P<WS>\s+)
  | (?P<CMT>--[^\n]*)
  | (?P<NUM>\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)
  | (?P<ID>[A-Za-z_][A-Za-z0-9_]*)
  | (?P<OP>==|~=|<=|>=|[+\-*/%()\[\]{},.=<>])
""", re.VERBOSE)

def tokenize(src):
    toks = []
    pos = 0
    line = 1
    while pos < len(src):
        m = TOKEN_RE.match(src, pos)
        if not m:
            raise SyntaxError(f"Line {line}: unexpected char {src[pos]!r}")
        kind = m.lastgroup
        val = m.group()
        line += val.count("\n")
        pos = m.end()
        if kind in ("WS", "CMT"):
            continue
        if kind == "ID" and val in KEYWORDS:
            toks.append(("KW", val, line))
        else:
            toks.append((kind, val, line))
    toks.append(("EOF", "", line))
    return toks


class LuaCompiler:
    def __init__(self, src):
        self.toks = tokenize(src)
        self.i = 0
        self.code = []
        self.is_temp_dst = []  # True iff instruction i wrote to an anonymous temp reg (safe for peephole fusion!)
        self.consts = []
        self.const_map = {}
        self.globals = {}
        self.assigned = set()   # globals written somewhere (typo guard)
        self.arrays = {}
        self.funcs = {}
        self.func_fixups = []
        self.scopes = []
        self.reg_top = 0
        self.break_stack = []

    def peek(self, off=0):
        idx = min(self.i + off, len(self.toks) - 1)
        return self.toks[idx]

    def eat(self, kind=None, val=None):
        t = self.toks[self.i]
        if kind and t[0] != kind:
            raise SyntaxError(f"Line {t[2]}: expected {kind} {val or ''}, got {t[0]} {t[1]!r}")
        if val is not None and t[1] != val:
            raise SyntaxError(f"Line {t[2]}: expected {val!r}, got {t[1]!r}")
        self.i += 1
        return t

    def match(self, kind, val=None):
        t = self.peek()
        if t[0] == kind and (val is None or t[1] == val):
            self.i += 1
            return True
        return False

    def add_const(self, v):
        fv = struct.unpack("<f", struct.pack("<f", float(v)))[0]
        key = struct.pack("<f", fv)
        if key not in self.const_map:
            self.const_map[key] = len(self.consts)
            self.consts.append(fv)
        return self.const_map[key]

    def get_global(self, name):
        if name not in self.globals:
            self.globals[name] = len(self.globals)
        return self.globals[name]

    def get_array(self, name):
        if name not in self.arrays:
            assert len(self.arrays) < 32, "Max 32 flat Lua arrays (32 x 256 floats)!"
            self.arrays[name] = len(self.arrays)
        return self.arrays[name]

    def lookup_local(self, name):
        for sc in reversed(self.scopes):
            if name in sc:
                return sc[name]
        return None

    def all_local_regs(self):
        s = set()
        for sc in self.scopes:
            s.update(sc.values())
        return s

    def alloc_reg(self, n=1):
        r = self.reg_top
        self.reg_top += n
        assert self.reg_top <= 64, "Lua function exceeded 64 registers!"
        return r

    def emit(self, w, temp_dst=False):
        idx = len(self.code)
        self.code.append(w)
        self.is_temp_dst.append(temp_dst)
        return idx

    def patch_jmp(self, idx, target=None):
        if target is None:
            target = len(self.code)
        rel = target - (idx + 1)
        op = self.code[idx] & 0xFF
        a  = (self.code[idx] >> 8) & 0xFF
        self.code[idx] = enc_abx(op, a, rel)

    def compile(self):
        self.scopes = [{}]
        self.reg_top = 0
        while self.peek()[0] != "EOF":
            if self.peek()[0] == "KW" and self.peek()[1] == "function":
                self.parse_func_def()
            elif self.peek()[0] == "KW" and self.peek()[1] == "local" and self.peek(1)[1] == "function":
                self.eat("KW", "local")
                self.parse_func_def()
            else:
                self.parse_stmt()
        self.emit(enc_abc(OP_RET, 0))

        for idx, base_a, fname in self.func_fixups:
            if fname not in self.funcs:
                raise NameError(f"Undefined Lua function {fname!r}")
            self.code[idx] = enc_abx(OP_CALL, base_a, self.funcs[fname])

        self.optimize_bytecode()
        self.thread_conditions()
        assert len(self.code) <= 16378, f"{len(self.code)} bytecode ops exceed LUA_MAX_CODE"
        assert len(self.globals) <= 256, f"{len(self.globals)} globals exceed the 256-entry table"
        for name in self.globals:
            assert name in self.assigned, f"global {name!r} is read but never assigned"
        return self.pack_binary()

    # --- Short-circuit safety for the JIT's fused compare + branch ---
    # The JIT folds `CMP A; JZ/JNZ A` into fcmp + b.cc: A is never written and the branch reads the FLAGS. So no other jump
    # may land on that branch, and nobody may read A afterwards. Chained `and` / `or` do both, hence:
    #   1) jump threading: a JZ/JNZ that lands on another JZ/JNZ of the same register goes straight to the final target;
    #   2) a NOP between CMP and branch (blocks fusion, costs no native code) wherever A is still needed as a value.
    def thread_conditions(self):
        CMPS, CONDS = {OP_EQ, OP_NE, OP_LT, OP_LE}, {OP_JZ, OP_JNZ}
        code = self.code; n = len(code)
        F = lambda w: (w & 0xFF, (w >> 8) & 0xFF, (w >> 16) & 0xFF, (w >> 24) & 0xFF)
        tgt = lambda pc: pc + 1 + dec_sbx(code[pc])
        for pc in range(n):
            op, a, _, _ = F(code[pc])
            if op not in CONDS: continue
            t = tgt(pc)
            for _ in range(64):
                if t >= n: break
                op2, a2, _, _ = F(code[t])
                if op2 == OP_JMP: t2 = tgt(t)
                elif op2 in CONDS and a2 == a: t2 = tgt(t) if op2 == op else t + 1
                else: break
                if t2 == t: break
                t = t2
            code[pc] = enc_abx(op, a, t - (pc + 1))

        def reads(w, r):
            op, a, bb, c = F(w)
            if op in (OP_SETG, OP_RET, OP_JZ, OP_JNZ): return r == a
            if op in (OP_GETARR, OP_MOV, OP_NEG, OP_NOT): return r == bb
            if op == OP_SETARR: return r in (a, bb)
            if op in (OP_ADD, OP_SUB, OP_MUL, OP_DIV, OP_MOD, OP_EQ, OP_NE, OP_LT, OP_LE): return r in (bb, c)
            if op in (OP_FMADD, OP_FMSUB): return r in (a, bb, c)
            if op == OP_MATH: return r == bb or (c in (5, 6) and r == bb + 1)
            if op in (OP_CALL, OP_SYS): return a <= r < a + 12
            if op == OP_FORLOOP: return a <= r <= a + 2
            return False

        def live(pc, r):  # may R[r] still be read from here on?
            todo, seen = [pc], set()
            while todo:
                p = todo.pop()
                if p in seen or p >= n: continue
                if len(seen) > 400: return True
                seen.add(p); w = code[p]; op, a, _, _ = F(w)
                if reads(w, r): return True
                if op == OP_RET: continue
                if op == OP_JMP: todo.append(tgt(p)); continue
                if op in CONDS or op == OP_FORLOOP: todo += [p + 1, tgt(p)]; continue
                if op in (OP_CALL, OP_SYS) and r >= a: continue
                if op not in (OP_NOP, OP_SETG, OP_SETARR) and a == r: continue
                todo.append(p + 1)
            return False

        landed = {tgt(pc) for pc in range(n) if F(code[pc])[0] in CONDS | {OP_JMP, OP_FORLOOP}}
        guard = set()
        for pc in range(n - 1):
            op, a, _, _ = F(code[pc]); op2, a2, _, _ = F(code[pc + 1])
            if op in CMPS and op2 in CONDS and a == a2 and (pc + 1 in landed or live(pc + 2, a) or live(tgt(pc + 1), a)):
                guard.add(pc + 1)
        new_pc, k = [0] * (n + 1), 0
        for pc in range(n):
            if pc in guard: k += 1
            new_pc[pc] = k; k += 1
        new_pc[n] = k
        out = []
        for pc in range(n):
            if pc in guard: out.append(enc_abc(OP_NOP, 0))
            w = code[pc]; op, a, _, _ = F(w)
            if op in CONDS | {OP_JMP, OP_FORLOOP}: w = enc_abx(op, a, new_pc[tgt(pc)] - (new_pc[pc] + 1))
            elif op == OP_CALL: w = enc_abx(op, a, new_pc[(w >> 16) & 0xFFFF])
            out.append(w)
        self.code = out
        self.funcs = {f: new_pc[p] for f, p in self.funcs.items()}

    # --- Basic-Block-Safe Peephole Optimizer (FMA Fusion, Dead MOV & Self-MOV Elimination!) ---
    def optimize_bytecode(self):
        REL_OPS = {OP_JMP, OP_JZ, OP_JNZ, OP_FORLOOP}
        PURE_ABC = {OP_LOADK, OP_MOV, OP_GETG, OP_GETARR, OP_ADD, OP_SUB, OP_MUL, OP_DIV, OP_MOD, OP_NEG, OP_NOT, OP_EQ, OP_NE, OP_LT, OP_LE}

        for _pass in range(4):
            n = len(self.code)
            # Find all control-flow targets (never fuse across a jump/call entry point!)
            targets = set(self.funcs.values())
            for pc, w in enumerate(self.code):
                op = w & 0xFF
                if op in REL_OPS:
                    targets.add(pc + 1 + dec_sbx(w))
                elif op == OP_CALL:
                    targets.add((w >> 16) & 0xFFFF)

            new_code = []
            new_temp = []
            old_to_new = [0] * (n + 1)
            pc = 0
            changed = False

            while pc < n:
                old_to_new[pc] = len(new_code)
                w = self.code[pc]
                op = w & 0xFF
                a  = (w >> 8) & 0xFF
                b  = (w >> 16) & 0xFF
                c  = (w >> 24) & 0xFF

                # 1) Drop self-MOV: MOV a, a
                if op == OP_MOV and a == b:
                    pc += 1
                    changed = True
                    continue

                if pc + 1 < n and (pc + 1) not in targets:
                    w2  = self.code[pc + 1]
                    op2 = w2 & 0xFF
                    a2  = (w2 >> 8) & 0xFF
                    b2  = (w2 >> 16) & 0xFF
                    c2  = (w2 >> 24) & 0xFF

                    # 2) FMA Fusion: MUL tmp, b, c; ADD dst, dst, tmp (or ADD dst, tmp, dst) -> FMADD dst, b, c
                    if op == OP_MUL and self.is_temp_dst[pc] and a != a2:
                        if op2 == OP_ADD and ((b2 == a2 and c2 == a) or (b2 == a and c2 == a2)):
                            new_code.append(enc_abc(OP_FMADD, a2, b, c))
                            new_temp.append(self.is_temp_dst[pc + 1])
                            old_to_new[pc + 1] = len(new_code) - 1
                            pc += 2
                            changed = True
                            continue
                        if op2 == OP_SUB and b2 == a2 and c2 == a:
                            new_code.append(enc_abc(OP_FMSUB, a2, b, c))
                            new_temp.append(self.is_temp_dst[pc + 1])
                            old_to_new[pc + 1] = len(new_code) - 1
                            pc += 2
                            changed = True
                            continue

                    # 3) Retarget pure temp op into following MOV: OP tmp, ...; MOV dst, tmp -> OP dst, ...
                    if op in PURE_ABC and self.is_temp_dst[pc] and op2 == OP_MOV and b2 == a:
                        new_code.append((w & ~0xFF00) | (a2 << 8))
                        new_temp.append(self.is_temp_dst[pc + 1])
                        old_to_new[pc + 1] = len(new_code) - 1
                        pc += 2
                        changed = True
                        continue

                    # 4) Retarget single-arg MATH into following MOV: MATH tmp, src, fn; MOV dst, tmp (only fn != min/max)
                    if op == OP_MATH and c not in (5, 6) and self.is_temp_dst[pc] and op2 == OP_MOV and b2 == a:
                        new_code.append((w & ~0xFF00) | (a2 << 8))
                        new_temp.append(self.is_temp_dst[pc + 1])
                        old_to_new[pc + 1] = len(new_code) - 1
                        pc += 2
                        changed = True
                        continue

                new_code.append(w)
                new_temp.append(self.is_temp_dst[pc])
                pc += 1
            old_to_new[n] = len(new_code)

            if not changed:
                break

            # Remap every relative jump, CALL target, and function table entry!
            # We need original pc -> new pc mapping for instructions kept in new_code.
            # Re-walk old pcs to find which old pc produced each new pc:
            new_to_old_end = {}
            for old_pc in range(n):
                np = old_to_new[old_pc]
                new_to_old_end[np] = old_pc  # last old_pc mapped into np

            for np, w in enumerate(new_code):
                op = w & 0xFF
                a  = (w >> 8) & 0xFF
                if op in REL_OPS:
                    orig_pc = new_to_old_end[np]
                    orig_tgt = orig_pc + 1 + dec_sbx(w)
                    new_tgt = old_to_new[orig_tgt]
                    new_code[np] = enc_abx(op, a, new_tgt - (np + 1))
                elif op == OP_CALL:
                    orig_tgt = (w >> 16) & 0xFFFF
                    new_code[np] = enc_abx(OP_CALL, a, old_to_new[orig_tgt])

            for fn in list(self.funcs.keys()):
                self.funcs[fn] = old_to_new[self.funcs[fn]]

            self.code = new_code
            self.is_temp_dst = new_temp

    def parse_func_def(self):
        jmp_over = self.emit(enc_abx(OP_JMP, 0, 0))
        self.eat("KW", "function")
        fname = self.eat("ID")[1]
        self.eat("OP", "(")
        params = []
        if not self.match("OP", ")"):
            while True:
                params.append(self.eat("ID")[1])
                if not self.match("OP", ","):
                    break
            self.eat("OP", ")")
        f_pc = len(self.code)
        assert len(params) <= 16, f"{fname}: {len(params)} parameters, the JIT passes 16 (LUA_MAX_PARAMS in emit_lua_vm.py)"
        self.funcs[fname] = f_pc
        saved_scopes, saved_top = self.scopes, self.reg_top
        self.scopes = [{}]
        self.reg_top = 0
        for p in params:
            self.scopes[0][p] = self.alloc_reg()
        self.parse_block({"end"})
        self.eat("KW", "end")
        r0 = self.alloc_reg()
        self.emit(enc_abx(OP_LOADK, r0, self.add_const(0.0)), temp_dst=True)
        self.emit(enc_abc(OP_RET, r0))
        self.scopes, self.reg_top = saved_scopes, saved_top
        self.patch_jmp(jmp_over)

    def parse_block(self, stop_kws):
        while self.peek()[0] != "EOF":
            if self.peek()[0] == "KW" and self.peek()[1] in stop_kws:
                break
            self.parse_stmt()

    def parse_stmt(self):
        t = self.peek()
        if t[0] == "KW":
            kw = t[1]
            if kw == "local":
                self.eat("KW", "local")
                names = [self.eat("ID")[1]]
                while self.match("OP", ","):
                    names.append(self.eat("ID")[1])
                if len(names) == 1 and self.match("OP", "="):
                    if self.peek()[1] == "{":
                        self.eat("OP", "{"); self.eat("OP", "}")
                        self.get_array(names[0])
                        return
                    r = self.alloc_reg()
                    self.parse_expr_into(r, is_temp=False)
                    self.reg_top = r + 1
                    self.scopes[-1][names[0]] = r
                    return
                if self.match("OP", "="):
                    regs = [self.alloc_reg() for _ in names]
                    if len(names) > 1 and self.is_call_ahead():
                        self.parse_call_multi(regs[0], len(names))
                    else:
                        for idx, r in enumerate(regs):
                            if idx > 0: self.eat("OP", ",")
                            self.parse_expr_into(r, is_temp=False)
                    self.reg_top = regs[-1] + 1
                    for nm, r in zip(names, regs):
                        self.scopes[-1][nm] = r
                else:
                    k0 = self.add_const(0.0)
                    for nm in names:
                        r = self.alloc_reg()
                        self.emit(enc_abx(OP_LOADK, r, k0))
                        self.scopes[-1][nm] = r
                return
            elif kw == "if":
                self.parse_if()
                return
            elif kw == "while":
                self.parse_while()
                return
            elif kw == "for":
                self.parse_for()
                return
            elif kw == "return":
                self.eat("KW", "return")
                if self.peek()[1] in ("end", "else", "elseif", "EOF"):
                    r = self.alloc_reg()
                    self.emit(enc_abx(OP_LOADK, r, self.add_const(0.0)), temp_dst=True)
                    self.emit(enc_abc(OP_RET, r))
                else:
                    saved = self.reg_top
                    r = self.parse_expr_reg()
                    self.emit(enc_abc(OP_RET, r))
                    self.reg_top = saved
                return
            elif kw == "break":
                self.eat("KW", "break")
                assert self.break_stack, "break outside loop!"
                self.break_stack[-1].append(self.emit(enc_abx(OP_JMP, 0, 0)))
                return

        # Assignment or Function Call
        saved = self.reg_top
        name = self.eat("ID")[1]
        if self.match("OP", "."):
            sub = self.eat("ID")[1]
            full = f"{name}.{sub}"
            r_dst = self.alloc_reg(8)
            self.parse_call_args_and_emit(full, r_dst, want_rets=0)
            self.reg_top = saved
            return
        if self.match("OP", "["):
            arr_id = self.get_array(name)
            r_idx = self.parse_expr_reg()
            self.eat("OP", "]")
            self.eat("OP", "=")
            r_val = self.parse_expr_reg()
            self.emit(enc_abc(OP_SETARR, r_idx, r_val, arr_id))
            self.reg_top = saved
            return
        if self.peek()[1] == "(":
            r_dst = self.alloc_reg(8)
            self.parse_call_args_and_emit(name, r_dst, want_rets=0)
            self.reg_top = saved
            return

        targets = [name]
        while self.match("OP", ","):
            targets.append(self.eat("ID")[1])
        self.eat("OP", "=")
        if len(targets) == 1 and self.peek()[1] == "{":
            self.eat("OP", "{"); self.eat("OP", "}")
            self.get_array(targets[0])
            self.reg_top = saved
            return

        # Single-target direct assignment (zero redundant MOVs!)
        if len(targets) == 1:
            nm = targets[0]
            loc = self.lookup_local(nm)
            if loc is not None:
                # Evaluate into a temp ONLY if needed; peephole retargets/fuses cleanly!
                r_tmp = self.alloc_reg()
                self.parse_expr_into(r_tmp, is_temp=True)
                self.emit(enc_abc(OP_MOV, loc, r_tmp))
            else:
                r_val = self.parse_expr_reg()
                self.assigned.add(nm); self.emit(enc_abx(OP_SETG, r_val, self.get_global(nm)))
            self.reg_top = saved
            return

        vals = [self.alloc_reg() for _ in targets]
        if len(targets) > 1 and self.is_call_ahead():
            self.parse_call_multi(vals[0], len(targets))
        else:
            for idx, r in enumerate(vals):
                if idx > 0: self.eat("OP", ",")
                self.parse_expr_into(r, is_temp=True)
        for nm, r in zip(targets, vals):
            loc = self.lookup_local(nm)
            if loc is not None:
                self.emit(enc_abc(OP_MOV, loc, r))
            else:
                self.assigned.add(nm); self.emit(enc_abx(OP_SETG, r, self.get_global(nm)))
        self.reg_top = saved

    def parse_if(self):
        self.eat("KW", "if")
        end_jmps = []
        while True:
            saved = self.reg_top
            rc = self.parse_expr_reg()
            self.eat("KW", "then")
            jz = self.emit(enc_abx(OP_JZ, rc, 0))
            self.reg_top = saved
            self.scopes.append({})
            sc_top = self.reg_top
            self.parse_block({"elseif", "else", "end"})
            self.scopes.pop(); self.reg_top = sc_top
            if self.peek()[1] in ("elseif", "else"):
                end_jmps.append(self.emit(enc_abx(OP_JMP, 0, 0)))
            self.patch_jmp(jz)
            if self.match("KW", "elseif"):
                continue
            elif self.match("KW", "else"):
                self.scopes.append({})
                sc_top = self.reg_top
                self.parse_block({"end"})
                self.scopes.pop(); self.reg_top = sc_top
                break
            else:
                break
        self.eat("KW", "end")
        for j in end_jmps:
            self.patch_jmp(j)

    def parse_while(self):
        self.eat("KW", "while")
        lp_pc = len(self.code)
        saved = self.reg_top
        rc = self.parse_expr_reg()
        self.eat("KW", "do")
        jz = self.emit(enc_abx(OP_JZ, rc, 0))
        self.reg_top = saved
        self.break_stack.append([])
        self.scopes.append({})
        sc_top = self.reg_top
        self.parse_block({"end"})
        self.scopes.pop(); self.reg_top = sc_top
        self.eat("KW", "end")
        back = self.emit(enc_abx(OP_JMP, 0, 0))
        self.patch_jmp(back, lp_pc)
        self.patch_jmp(jz)
        for bj in self.break_stack.pop():
            self.patch_jmp(bj)

    def parse_for(self):
        # Super-optimized numeric for: pre-header guard + single-op OP_FORLOOP at loop tail!
        self.eat("KW", "for")
        var = self.eat("ID")[1]
        self.eat("OP", "=")
        saved = self.reg_top
        r_var  = self.alloc_reg()
        r_stop = self.alloc_reg()
        r_step = self.alloc_reg()
        self.parse_expr_into(r_var, is_temp=False)
        self.reg_top = r_step + 1
        self.eat("OP", ",")
        self.parse_expr_into(r_stop, is_temp=False)
        self.reg_top = r_step + 1
        if self.match("OP", ","):
            self.parse_expr_into(r_step, is_temp=False)
        else:
            self.emit(enc_abx(OP_LOADK, r_step, self.add_const(1.0)))
        self.reg_top = r_step + 1
        self.eat("KW", "do")
        # Entry guard: if start > stop, skip loop completely
        r_cmp = self.alloc_reg()
        self.emit(enc_abc(OP_LE, r_cmp, r_var, r_stop), temp_dst=True)
        jz = self.emit(enc_abx(OP_JZ, r_cmp, 0))
        self.reg_top = r_step + 1 # free r_cmp immediately!
        body_pc = len(self.code)
        self.break_stack.append([])
        self.scopes.append({var: r_var})
        sc_top = self.reg_top
        self.parse_block({"end"})
        self.scopes.pop(); self.reg_top = sc_top
        self.eat("KW", "end")
        # Single-op fused loop step + test + back-branch (3 native AArch64 insns in JIT!)
        fl = self.emit(enc_abx(OP_FORLOOP, r_var, 0))
        self.patch_jmp(fl, body_pc)
        self.patch_jmp(jz)
        for bj in self.break_stack.pop():
            self.patch_jmp(bj)
        self.reg_top = saved

    def is_call_ahead(self):
        if self.peek(0)[0] != "ID": return False
        if self.peek(1)[1] == "(": return True
        if self.peek(1)[1] == "." and self.peek(2)[0] == "ID" and self.peek(3)[1] == "(": return True
        return False

    def parse_call_multi(self, r_base, n_rets):
        name = self.eat("ID")[1]
        if self.match("OP", "."):
            name = f"{name}.{self.eat('ID')[1]}"
        self.parse_call_args_and_emit(name, r_base, want_rets=n_rets)

    def parse_call_args_and_emit(self, full_name, r_base, want_rets=1):
        self.eat("OP", "(")
        saved = self.reg_top
        # Special-case 1-arg math.* (sin/cos/sqrt/abs/floor): no need to copy arg into r_base!
        if full_name in MATH_FUNCS and MATH_FUNCS[full_name][1] == 1:
            mid, _ = MATH_FUNCS[full_name]
            r_arg = self.parse_expr_reg()
            self.eat("OP", ")")
            self.emit(enc_abc(OP_MATH, r_base, r_arg, mid), temp_dst=(r_base >= saved))
            self.reg_top = max(saved, r_base + max(1, want_rets))
            return
        if full_name in MATH_FUNCS and MATH_FUNCS[full_name][1] == 0:
            mid, _ = MATH_FUNCS[full_name]
            self.eat("OP", ")")
            self.emit(enc_abc(OP_MATH, r_base, 0, mid), temp_dst=(r_base >= saved))
            self.reg_top = max(saved, r_base + max(1, want_rets))
            return

        arg_regs = []
        if not self.match("OP", ")"):
            k = 0
            while True:
                ra = max(r_base + k, self.reg_top)
                if ra >= self.reg_top: self.reg_top = ra + 1
                self.parse_expr_into(ra, is_temp=True)
                arg_regs.append(ra)
                k += 1
                if not self.match("OP", ","):
                    break
            self.eat("OP", ")")
        for k, ra in enumerate(arg_regs):
            if ra != r_base + k:
                self.emit(enc_abc(OP_MOV, r_base + k, ra))
        self.reg_top = max(saved, r_base + max(1, want_rets))

        if full_name in MATH_FUNCS:
            mid, nargs = MATH_FUNCS[full_name]
            assert len(arg_regs) == nargs, f"{full_name} expects {nargs} args, got {len(arg_regs)}"
            self.emit(enc_abc(OP_MATH, r_base, r_base, mid))
        elif full_name in SYS_APIS:
            sid, nargs, nrets = SYS_APIS[full_name]
            assert len(arg_regs) == nargs, f"{full_name} expects {nargs} args, got {len(arg_regs)}"
            self.emit(enc_abc(OP_SYS, r_base, sid, nrets))
        else:
            idx = self.emit(enc_abx(OP_CALL, r_base, 0))
            self.func_fixups.append((idx, r_base, full_name))

    # --- Direct-Operand Expression Parser (zero unnecessary MOVs for local vars!) ---
    def parse_expr_reg(self):
        """Evaluate expression; if it's a bare local var, return its register directly (0 MOVs!)."""
        return self.parse_or_reg()

    def parse_expr_into(self, dst, is_temp=True):
        r = self.parse_or_reg(hint_dst=dst, hint_temp=is_temp)
        if r != dst:
            self.emit(enc_abc(OP_MOV, dst, r), temp_dst=is_temp)

    def parse_or_reg(self, hint_dst=None, hint_temp=True):
        r = self.parse_and_reg(hint_dst=hint_dst, hint_temp=hint_temp)
        if self.peek()[0] == "KW" and self.peek()[1] == "or":
            dst = hint_dst if hint_dst is not None else self.alloc_reg()
            if r != dst:
                self.emit(enc_abc(OP_MOV, dst, r), temp_dst=hint_temp)
            while self.match("KW", "or"):
                jnz = self.emit(enc_abx(OP_JNZ, dst, 0))
                self.parse_and_into(dst, is_temp=hint_temp)
                self.patch_jmp(jnz)
            return dst
        return r

    def parse_and_into(self, dst, is_temp=True):
        r = self.parse_and_reg(hint_dst=dst, hint_temp=is_temp)
        if r != dst:
            self.emit(enc_abc(OP_MOV, dst, r), temp_dst=is_temp)

    def parse_and_reg(self, hint_dst=None, hint_temp=True):
        r = self.parse_cmp_reg(hint_dst=hint_dst, hint_temp=hint_temp)
        if self.peek()[0] == "KW" and self.peek()[1] == "and":
            dst = hint_dst if hint_dst is not None else self.alloc_reg()
            if r != dst:
                self.emit(enc_abc(OP_MOV, dst, r), temp_dst=hint_temp)
            while self.match("KW", "and"):
                jz = self.emit(enc_abx(OP_JZ, dst, 0))
                r2 = self.parse_cmp_reg(hint_dst=dst, hint_temp=hint_temp)
                if r2 != dst:
                    self.emit(enc_abc(OP_MOV, dst, r2), temp_dst=hint_temp)
                self.patch_jmp(jz)
            return dst
        return r

    def parse_cmp_reg(self, hint_dst=None, hint_temp=True):
        r1 = self.parse_add_reg(hint_dst=None)
        while self.peek()[1] in ("==", "~=", "<", "<=", ">", ">="):
            op = self.eat("OP")[1]
            saved = self.reg_top
            r2 = self.parse_add_reg(hint_dst=None)
            dst = hint_dst if hint_dst is not None else self.alloc_reg()
            td = hint_temp if hint_dst is not None else True
            if op == "==": self.emit(enc_abc(OP_EQ, dst, r1, r2), temp_dst=td)
            elif op == "~=": self.emit(enc_abc(OP_NE, dst, r1, r2), temp_dst=td)
            elif op == "<":  self.emit(enc_abc(OP_LT, dst, r1, r2), temp_dst=td)
            elif op == "<=": self.emit(enc_abc(OP_LE, dst, r1, r2), temp_dst=td)
            elif op == ">":  self.emit(enc_abc(OP_LT, dst, r2, r1), temp_dst=td)
            elif op == ">=": self.emit(enc_abc(OP_LE, dst, r2, r1), temp_dst=td)
            self.reg_top = max(saved, dst + 1) if hint_dst is None else saved
            r1 = dst
        return r1

    def parse_add_reg(self, hint_dst=None, hint_temp=True):
        saved0 = self.reg_top
        r1 = self.parse_mul_reg(hint_dst=None)
        while self.peek()[1] in ("+", "-"):
            op = self.eat("OP")[1]
            saved = self.reg_top
            r2 = self.parse_mul_reg(hint_dst=None)
            is_last = self.peek()[1] not in ("+", "-")
            if hint_dst is not None and is_last:
                dst = hint_dst; td = hint_temp
            elif r1 >= saved0:
                dst = r1; td = True  # reuse dead LHS temp -> enables MUL+ADD -> FMADD fusion & cuts reg pressure!
            else:
                dst = self.alloc_reg(); td = True
            self.emit(enc_abc(OP_ADD if op == "+" else OP_SUB, dst, r1, r2), temp_dst=td)
            self.reg_top = max(saved0, dst + 1) if (dst != hint_dst) else saved0
            r1 = dst
        return r1

    def parse_mul_reg(self, hint_dst=None, hint_temp=True):
        saved0 = self.reg_top
        r1 = self.parse_unary_reg(hint_dst=None)
        while self.peek()[1] in ("*", "/", "%"):
            op = self.eat("OP")[1]
            saved = self.reg_top
            r2 = self.parse_unary_reg(hint_dst=None)
            is_last = self.peek()[1] not in ("*", "/", "%")
            if hint_dst is not None and is_last:
                dst = hint_dst; td = hint_temp
            elif r1 >= saved0:
                dst = r1; td = True
            else:
                dst = self.alloc_reg(); td = True
            opc = {"*": OP_MUL, "/": OP_DIV, "%": OP_MOD}[op]
            self.emit(enc_abc(opc, dst, r1, r2), temp_dst=td)
            self.reg_top = max(saved0, dst + 1) if (dst != hint_dst) else saved0
            r1 = dst
        return r1

    def parse_unary_reg(self, hint_dst=None, hint_temp=True):
        if self.match("OP", "-"):
            # Constant-fold negative literals directly! (-3.5 -> LOADK -3.5, zero OP_NEG!)
            if self.peek()[0] == "NUM":
                val = -float(self.eat("NUM")[1])
                dst = hint_dst if hint_dst is not None else self.alloc_reg()
                self.emit(enc_abx(OP_LOADK, dst, self.add_const(val)), temp_dst=(hint_temp if hint_dst is not None else True))
                return dst
            r = self.parse_unary_reg(hint_dst=None)
            dst = hint_dst if hint_dst is not None else self.alloc_reg()
            self.emit(enc_abc(OP_NEG, dst, r), temp_dst=(hint_temp if hint_dst is not None else True))
            return dst
        elif self.match("KW", "not"):
            r = self.parse_unary_reg(hint_dst=None)
            dst = hint_dst if hint_dst is not None else self.alloc_reg()
            self.emit(enc_abc(OP_NOT, dst, r), temp_dst=(hint_temp if hint_dst is not None else True))
            return dst
        return self.parse_primary_reg(hint_dst=hint_dst, hint_temp=hint_temp)

    def parse_primary_reg(self, hint_dst=None, hint_temp=True):
        t = self.peek()
        if t[0] == "NUM":
            self.eat("NUM")
            dst = hint_dst if hint_dst is not None else self.alloc_reg()
            self.emit(enc_abx(OP_LOADK, dst, self.add_const(float(t[1]))), temp_dst=(hint_temp if hint_dst is not None else True))
            return dst
        elif t[0] == "KW" and t[1] == "true":
            self.eat("KW")
            dst = hint_dst if hint_dst is not None else self.alloc_reg()
            self.emit(enc_abx(OP_LOADK, dst, self.add_const(1.0)), temp_dst=(hint_temp if hint_dst is not None else True))
            return dst
        elif t[0] == "KW" and t[1] in ("false", "nil"):
            self.eat("KW")
            dst = hint_dst if hint_dst is not None else self.alloc_reg()
            self.emit(enc_abx(OP_LOADK, dst, self.add_const(0.0)), temp_dst=(hint_temp if hint_dst is not None else True))
            return dst
        elif self.match("OP", "("):
            r = self.parse_or_reg(hint_dst=hint_dst, hint_temp=hint_temp)
            self.eat("OP", ")")
            return r
        elif t[0] == "ID":
            name = self.eat("ID")[1]
            if self.match("OP", "."):
                full = f"{name}.{self.eat('ID')[1]}"
                dst = hint_dst if hint_dst is not None else self.alloc_reg()
                self.parse_call_args_and_emit(full, dst, want_rets=1)
                return dst
            elif self.peek()[1] == "(":
                dst = hint_dst if hint_dst is not None else self.alloc_reg()
                self.parse_call_args_and_emit(name, dst, want_rets=1)
                return dst
            elif self.match("OP", "["):
                arr_id = self.get_array(name)
                saved = self.reg_top
                r_idx = self.parse_expr_reg()
                self.eat("OP", "]")
                dst = hint_dst if hint_dst is not None else self.alloc_reg()
                td = hint_temp if hint_dst is not None else True
                self.emit(enc_abc(OP_GETARR, dst, r_idx, arr_id), temp_dst=td)
                if hint_dst is None:
                    self.reg_top = max(saved, dst + 1)
                else:
                    self.reg_top = saved
                return dst
            else:
                loc = self.lookup_local(name)
                if loc is not None:
                    return loc  # ZERO MOVs!!
                dst = hint_dst if hint_dst is not None else self.alloc_reg()
                self.emit(enc_abx(OP_GETG, dst, self.get_global(name)), temp_dst=(hint_temp if hint_dst is not None else True))
                return dst
        else:
            raise SyntaxError(f"Line {t[2]}: unexpected token {t}")

    def pack_binary(self):
        pc_init   = self.funcs.get("on_init",      0xFFFFFFFF)
        pc_update = self.funcs.get("on_update",    0xFFFFFFFF)
        pc_hit    = self.funcs.get("on_hit",       0xFFFFFFFF)
        pc_key    = self.funcs.get("on_key",       0xFFFFFFFF)
        pc_mbtn   = self.funcs.get("on_mouse_btn", 0xFFFFFFFF)
        hdr = struct.pack(
            "<16I",
            0x41554C4E,
            2,                     # NLUA v2 (backward-compatible + FMADD/FMSUB/FORLOOP!)
            len(self.code),
            len(self.consts),
            len(self.globals),
            pc_init,
            pc_update,
            pc_hit,
            pc_key,
            pc_mbtn,
            0, 0, 0, 0, 0, 0,
        )
        body = struct.pack(f"<{len(self.code)}I", *self.code) if self.code else b""
        kdat = struct.pack(f"<{len(self.consts)}f", *self.consts) if self.consts else b""
        return hdr + body + kdat


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: luac_nlua.py <input.lua> <output.nlua>")
        sys.exit(1)
    src = open(sys.argv[1]).read()
    comp = LuaCompiler(src)
    blob = comp.compile()
    open(sys.argv[2], "wb").write(blob)
    print(
        f"Compiled {sys.argv[1]} -> {sys.argv[2]}: {len(blob)} bytes "
        f"({len(comp.code)} bytecode ops, {len(comp.consts)} consts, "
        f"{len(comp.globals)} globals, {len(comp.arrays)} arrays, funcs={comp.funcs})"
    )
