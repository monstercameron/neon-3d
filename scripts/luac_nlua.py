#!/usr/bin/env python3
"""
luac_nlua.py — Real Lua-to-.nlua Register Bytecode Compiler for neon-3d's pure-zerolang AArch64 Lua VM.

Compiles idiomatic Lua gameplay scripts (functions, locals, globals, arrays, if/elseif/else,
while, numeric for, math.*, ecs.*, phys.*, fps.*, light.*, hud.*) into compact 32-bit
register bytecode (.nlua, magic "NLUA") executed directly by the native AArch64 VM in neon3d_m1_obj.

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
OP_GETARR  = 0x05  # A, B, C   : R[A] = ARR[C*64 + int(R[B])] (up to 16 arrays x 64 floats = 1024 floats!)
OP_SETARR  = 0x06  # A, B, C   : ARR[C*64 + int(R[A])] = R[B]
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
OP_RET     = 0x16  # A         : return R[A] (pop frame or exit VM)
OP_MATH    = 0x17  # A, B, C   : 0=sin, 1=cos, 2=sqrt, 3=abs, 4=floor, 5=min(B,B+1), 6=max(B,B+1), 7=random
OP_SYS     = 0x18  # A, B, C   : Native API call B with args/rets at R[A..]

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

# Native Engine / ECS / Jolt Physics / FPS / Lights / HUD APIs: (sys_id, n_args, n_rets)
SYS_APIS = {
    # ECS Entity API
    "ecs.count":          (0,  0, 1),
    "ecs.get_mask":       (1,  1, 1),
    "ecs.get_flags":      (2,  1, 1),
    "ecs.get_pos":        (3,  1, 3),
    "ecs.set_pos":        (4,  4, 0),
    "ecs.get_vel":        (5,  1, 3),
    "ecs.set_vel":        (6,  4, 0),
    "ecs.get_angvel":     (7,  1, 3),
    "ecs.set_angvel":     (8,  4, 0),
    "ecs.set_rot_y":      (9,  2, 0),  # (eid, yaw_rad) -> sets Y-axis rotation quat!
    "ecs.reset_entity":   (10, 1, 0),
    "ecs.reset_all":      (11, 0, 0),
    # Jolt Physics API
    "phys.apply_impulse": (12, 7, 0),  # (eid, jx, jy, jz, rx, ry, rz)
    "phys.explode":       (13, 5, 0),  # (cx, cy, cz, radius, strength)
    "phys.set_gravity":   (14, 1, 0),  # (gy)
    "phys.raycast":       (15, 1, 5),  # (impulse) -> eid, hx, hy, hz, is_target (-1 if miss)
    # FPS Player & Camera API
    "fps.get_pos":        (16, 0, 3),
    "fps.set_pos":        (17, 3, 0),
    "fps.get_look":       (18, 0, 2),
    "fps.set_look":       (19, 2, 0),
    "fps.set_recoil":     (20, 1, 0),
    "fps.trigger_muzzle": (21, 1, 0),
    "fps.jump":           (22, 1, 0),
    "fps.is_key_down":    (23, 1, 1),
    # Dynamic Tiled Lights & FX API
    "light.set_pos":      (24, 5, 0),  # (idx, x, y, z, radius)
    "light.set_color":    (25, 4, 0),  # (idx, r, g, b)
    "light.spark":        (26, 4, 0),  # (x, y, z, dur)
    # HUD Score / Combo Telemetry API
    "hud.set_score":      (27, 2, 0),  # (score, combo)
    "hud.set_mode":       (28, 1, 0),  # (mode_u32)
    # Full Lua-Driven FPS Character & Weapon APIs
    "fps.set_clip":       (29, 1, 0),  # (clip_id: 0=Idle, 1=Walk, 2=Run)
    "fps.play_action":    (30, 2, 0),  # (clip_id: 3=Fire, 4=Reload, dur_s)
    "fps.is_grounded":    (31, 0, 1),  # () -> 0 or 1
    "fps.move_collide":   (32, 4, 0),  # (dx, dz, crouch_01, dt) -> moves + capsule-collides + gravity!
    "fps.get_action":     (33, 0, 1),  # () -> active one-shot clip (0=none, 3=Fire, 4=Reload)
}

def enc_abc(op, a, b=0, c=0):
    assert 0 <= op <= 255 and 0 <= a <= 255 and 0 <= b <= 255 and 0 <= c <= 255, (op, a, b, c)
    return (op & 0xFF) | ((a & 0xFF) << 8) | ((b & 0xFF) << 16) | ((c & 0xFF) << 24)

def enc_abx(op, a, bx):
    assert 0 <= op <= 255 and 0 <= a <= 255 and -32768 <= bx <= 65535, (op, a, bx)
    return (op & 0xFF) | ((a & 0xFF) << 8) | ((bx & 0xFFFF) << 16)

# --- Lexer ---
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

# --- Parser & Register Code Generator ---
class LuaCompiler:
    def __init__(self, src):
        self.toks = tokenize(src)
        self.i = 0
        self.code = []
        self.consts = []
        self.const_map = {}
        self.globals = {}   # name -> global slot (0..255)
        self.arrays = {}    # name -> array slot (0..15)
        self.funcs = {}     # name -> pc
        self.func_fixups = [] # (code_idx, op_a, name)
        self.scopes = []    # list of dict(local_name -> reg)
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
            assert len(self.arrays) < 16, "Max 16 flat Lua arrays (16 x 64 floats)!"
            self.arrays[name] = len(self.arrays)
        return self.arrays[name]

    def lookup_local(self, name):
        for sc in reversed(self.scopes):
            if name in sc:
                return sc[name]
        return None

    def alloc_reg(self, n=1):
        r = self.reg_top
        self.reg_top += n
        assert self.reg_top <= 64, "Lua function exceeded 64 registers!"
        return r

    def emit(self, w):
        idx = len(self.code)
        self.code.append(w)
        return idx

    def patch_jmp(self, idx, target=None):
        if target is None:
            target = len(self.code)
        rel = target - (idx + 1)
        op = self.code[idx] & 0xFF
        a  = (self.code[idx] >> 8) & 0xFF
        self.code[idx] = enc_abx(op, a, rel)

    def compile(self):
        # Top-level statements run as an implicit init preamble if any, plus function defs!
        init_stmts_start = len(self.code)
        top_code = []
        self.scopes = [{}]
        self.reg_top = 0
        # Parse top-level items: functions are emitted after a JMP over them, or top-level init jumps cleanly!
        # Even cleaner: parse all top-level statements & function defs; jump around function bodies!
        while self.peek()[0] != "EOF":
            if self.peek()[0] == "KW" and self.peek()[1] == "function":
                self.parse_func_def()
            elif self.peek()[0] == "KW" and self.peek()[1] == "local" and self.peek(1)[1] == "function":
                self.eat("KW", "local")
                self.parse_func_def()
            else:
                self.parse_stmt()
        # End top-level script with RET 0 (if someone wants top-level init!)
        self.emit(enc_abc(OP_RET, 0))

        # Patch user function CALL targets!
        for idx, base_a, fname in self.func_fixups:
            if fname not in self.funcs:
                raise NameError(f"Undefined Lua function {fname!r}")
            self.code[idx] = enc_abx(OP_CALL, base_a, self.funcs[fname])

        return self.pack_binary()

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
        self.funcs[fname] = f_pc
        saved_scopes, saved_top = self.scopes, self.reg_top
        self.scopes = [{}]
        self.reg_top = 0
        for p in params:
            self.scopes[0][p] = self.alloc_reg()
        self.parse_block({"end"})
        self.eat("KW", "end")
        # Implicit return 0.0
        r0 = self.alloc_reg()
        self.emit(enc_abx(OP_LOADK, r0, self.add_const(0.0)))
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
                # Check for flat array declaration: local arr = {}
                if len(names) == 1 and self.match("OP", "="):
                    if self.peek()[1] == "{":
                        self.eat("OP", "{"); self.eat("OP", "}")
                        self.get_array(names[0])
                        return
                    regs = [self.alloc_reg() for _ in names]
                    self.parse_expr_into(regs[0])
                    self.scopes[-1][names[0]] = regs[0]
                    return
                if self.match("OP", "="):
                    regs = [self.alloc_reg() for _ in names]
                    # Multi-return native call: local x, y, z = ecs.get_pos(eid)
                    if len(names) > 1 and self.is_call_ahead():
                        self.parse_call_multi(regs[0], len(names))
                    else:
                        for idx, r in enumerate(regs):
                            if idx > 0: self.eat("OP", ",")
                            self.parse_expr_into(r)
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
                    self.emit(enc_abx(OP_LOADK, r, self.add_const(0.0)))
                    self.emit(enc_abc(OP_RET, r))
                else:
                    saved = self.reg_top
                    r = self.alloc_reg()
                    self.parse_expr_into(r)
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
        # Dotted call: ecs.set_pos(...)
        if self.match("OP", "."):
            sub = self.eat("ID")[1]
            full = f"{name}.{sub}"
            r_dst = self.alloc_reg(8)
            self.parse_call_args_and_emit(full, r_dst, want_rets=0)
            self.reg_top = saved
            return
        # Array element assign: arr[idx] = val
        if self.match("OP", "["):
            arr_id = self.get_array(name)
            r_idx = self.alloc_reg()
            self.parse_expr_into(r_idx)
            self.eat("OP", "]")
            self.eat("OP", "=")
            r_val = self.alloc_reg()
            self.parse_expr_into(r_val)
            self.emit(enc_abc(OP_SETARR, r_idx, r_val, arr_id))
            self.reg_top = saved
            return
        # Direct user function call: foo(...)
        if self.peek()[1] == "(":
            r_dst = self.alloc_reg(8)
            self.parse_call_args_and_emit(name, r_dst, want_rets=0)
            self.reg_top = saved
            return
        # Multi or single variable assignment: a, b = ... or arr = {}
        targets = [name]
        while self.match("OP", ","):
            targets.append(self.eat("ID")[1])
        self.eat("OP", "=")
        if len(targets) == 1 and self.peek()[1] == "{":
            self.eat("OP", "{"); self.eat("OP", "}")
            self.get_array(targets[0])
            self.reg_top = saved
            return
        vals = [self.alloc_reg() for _ in targets]
        if len(targets) > 1 and self.is_call_ahead():
            self.parse_call_multi(vals[0], len(targets))
        else:
            for idx, r in enumerate(vals):
                if idx > 0: self.eat("OP", ",")
                self.parse_expr_into(r)
        for nm, r in zip(targets, vals):
            loc = self.lookup_local(nm)
            if loc is not None:
                self.emit(enc_abc(OP_MOV, loc, r))
            else:
                self.emit(enc_abx(OP_SETG, r, self.get_global(nm)))
        self.reg_top = saved

    def parse_if(self):
        self.eat("KW", "if")
        end_jmps = []
        while True:
            saved = self.reg_top
            rc = self.alloc_reg()
            self.parse_expr_into(rc)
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
        rc = self.alloc_reg()
        self.parse_expr_into(rc)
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
        # Numeric for: for i = start, stop [, step] do ... end
        self.eat("KW", "for")
        var = self.eat("ID")[1]
        self.eat("OP", "=")
        saved = self.reg_top
        r_var  = self.alloc_reg()
        r_stop = self.alloc_reg()
        r_step = self.alloc_reg()
        self.parse_expr_into(r_var)
        self.eat("OP", ",")
        self.parse_expr_into(r_stop)
        if self.match("OP", ","):
            self.parse_expr_into(r_step)
        else:
            self.emit(enc_abx(OP_LOADK, r_step, self.add_const(1.0)))
        self.eat("KW", "do")
        lp_pc = len(self.code)
        r_cmp = self.alloc_reg()
        self.emit(enc_abc(OP_LE, r_cmp, r_var, r_stop))
        jz = self.emit(enc_abx(OP_JZ, r_cmp, 0))
        self.break_stack.append([])
        self.scopes.append({var: r_var})
        sc_top = self.reg_top
        self.parse_block({"end"})
        self.scopes.pop(); self.reg_top = sc_top
        self.eat("KW", "end")
        self.emit(enc_abc(OP_ADD, r_var, r_var, r_step))
        back = self.emit(enc_abx(OP_JMP, 0, 0))
        self.patch_jmp(back, lp_pc)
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
        # Place arguments contiguously starting at r_base!
        # Ensure reg_top >= r_base + max(8, want_rets) while evaluating args!
        arg_regs = []
        if not self.match("OP", ")"):
            k = 0
            while True:
                ra = max(r_base + k, self.reg_top)
                if ra >= self.reg_top: self.reg_top = ra + 1
                self.parse_expr_into(ra)
                arg_regs.append(ra)
                k += 1
                if not self.match("OP", ","):
                    break
            self.eat("OP", ")")
        # Compact args into r_base + 0 .. r_base + len-1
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
            # User Lua function call! Frame shifts by r_base so args land directly in callee r0..rN-1!
            idx = self.emit(enc_abx(OP_CALL, r_base, 0))
            self.func_fixups.append((idx, r_base, full_name))

    # --- Precedence-Climbing Expression Parser ---
    def parse_expr_into(self, dst):
        self.parse_or(dst)

    def parse_or(self, dst):
        self.parse_and(dst)
        while self.match("KW", "or"):
            jnz = self.emit(enc_abx(OP_JNZ, dst, 0))
            self.parse_and(dst)
            self.patch_jmp(jnz)

    def parse_and(self, dst):
        self.parse_cmp(dst)
        while self.match("KW", "and"):
            jz = self.emit(enc_abx(OP_JZ, dst, 0))
            self.parse_cmp(dst)
            self.patch_jmp(jz)

    def parse_cmp(self, dst):
        self.parse_add(dst)
        while self.peek()[1] in ("==", "~=", "<", "<=", ">", ">="):
            op = self.eat("OP")[1]
            saved = self.reg_top
            r2 = self.alloc_reg()
            self.parse_add(r2)
            if op == "==": self.emit(enc_abc(OP_EQ, dst, dst, r2))
            elif op == "~=": self.emit(enc_abc(OP_NE, dst, dst, r2))
            elif op == "<":  self.emit(enc_abc(OP_LT, dst, dst, r2))
            elif op == "<=": self.emit(enc_abc(OP_LE, dst, dst, r2))
            elif op == ">":  self.emit(enc_abc(OP_LT, dst, r2, dst))
            elif op == ">=": self.emit(enc_abc(OP_LE, dst, r2, dst))
            self.reg_top = saved

    def parse_add(self, dst):
        self.parse_mul(dst)
        while self.peek()[1] in ("+", "-"):
            op = self.eat("OP")[1]
            saved = self.reg_top
            r2 = self.alloc_reg()
            self.parse_mul(r2)
            self.emit(enc_abc(OP_ADD if op == "+" else OP_SUB, dst, dst, r2))
            self.reg_top = saved

    def parse_mul(self, dst):
        self.parse_unary(dst)
        while self.peek()[1] in ("*", "/", "%"):
            op = self.eat("OP")[1]
            saved = self.reg_top
            r2 = self.alloc_reg()
            self.parse_unary(r2)
            opc = {"*": OP_MUL, "/": OP_DIV, "%": OP_MOD}[op]
            self.emit(enc_abc(opc, dst, dst, r2))
            self.reg_top = saved

    def parse_unary(self, dst):
        if self.match("OP", "-"):
            self.parse_unary(dst)
            self.emit(enc_abc(OP_NEG, dst, dst))
        elif self.match("KW", "not"):
            self.parse_unary(dst)
            self.emit(enc_abc(OP_NOT, dst, dst))
        else:
            self.parse_primary(dst)

    def parse_primary(self, dst):
        t = self.peek()
        if t[0] == "NUM":
            self.eat("NUM")
            self.emit(enc_abx(OP_LOADK, dst, self.add_const(float(t[1]))))
        elif t[0] == "KW" and t[1] == "true":
            self.eat("KW")
            self.emit(enc_abx(OP_LOADK, dst, self.add_const(1.0)))
        elif t[0] == "KW" and t[1] in ("false", "nil"):
            self.eat("KW")
            self.emit(enc_abx(OP_LOADK, dst, self.add_const(0.0)))
        elif self.match("OP", "("):
            self.parse_expr_into(dst)
            self.eat("OP", ")")
        elif t[0] == "ID":
            name = self.eat("ID")[1]
            if self.match("OP", "."):
                full = f"{name}.{self.eat('ID')[1]}"
                self.parse_call_args_and_emit(full, dst, want_rets=1)
            elif self.peek()[1] == "(":
                self.parse_call_args_and_emit(name, dst, want_rets=1)
            elif self.match("OP", "["):
                arr_id = self.get_array(name)
                saved = self.reg_top
                r_idx = self.alloc_reg()
                self.parse_expr_into(r_idx)
                self.eat("OP", "]")
                self.emit(enc_abc(OP_GETARR, dst, r_idx, arr_id))
                self.reg_top = saved
            else:
                loc = self.lookup_local(name)
                if loc is not None:
                    if loc != dst:
                        self.emit(enc_abc(OP_MOV, dst, loc))
                else:
                    self.emit(enc_abx(OP_GETG, dst, self.get_global(name)))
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
            0x41554C4E,            # magic "NLUA"
            1,                     # version
            len(self.code),        # n_code
            len(self.consts),      # n_consts
            len(self.globals),     # n_globals
            pc_init,               # pc_on_init
            pc_update,             # pc_on_update
            pc_hit,                # pc_on_hit
            pc_key,                # pc_on_key
            pc_mbtn,               # pc_on_mouse_btn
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
