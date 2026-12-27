#!/usr/bin/env python3
"""
Scripted Wayland harness for the NEON-3D shooting range.

Runs the *real interactive binary* against a tiny in-process Wayland compositor (`--wl-socket`),
so a script can walk, look, shoot and press keys exactly as a player would - without touching
the desktop session. Frames come back through wl_shm; world state is read from /proc/<pid>/mem.

    from harness import Game
    with Game() as g:
        g.run(1.0, keys="W")        # hold W for one second
        g.look_at(0.0, 0.6, 9.0)    # mouse-look onto a world point (raw relative-pointer events)
        g.click(); g.run(0.5)
        g.png("/tmp/frame.png")
        print(g.player(), g.ent(12))
"""
import array, ctypes, math, mmap, os, select, signal, socket, struct, subprocess, sys, tempfile, threading, time, zlib
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SCENE = ["assets/pistol_fps.obj", "--fps", "--tex", "assets/pistol_range.n3vt", "--anim", "assets/pistol.skl", "--ecs", "assets/pistol_range.ecs",
         "--lua", "assets/range_game.nlua", "--fx-ultra"]
KEYS = dict(W=17, A=30, S=31, D=32, SHIFT=42, CTRL=29, SPACE=57, M=50, R=19, G=34, V=47, T=20, X=45, F=33, E=18, Q=16,
            ESC=1, F5=63, LEFT=105, RIGHT=106, UP=103, DOWN=108, H=35, Y=21, U=22, K=37)
BTN_LEFT = 272
ARENA = 1536 * 1024 * 1024
OFF_STATE, OFF_ECS_HDR, OFF_ECS_COMP = 0x0D920000, 0x55000000, 0x55001000
OFF_LUA_VM = 0x553C0000


def write_png(path, rgb):
    h, w, _ = rgb.shape
    raw = np.concatenate([np.zeros((h, 1), np.uint8), rgb.reshape(h, w * 3)], axis=1).tobytes()
    ch = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + ch(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) +
                ch(b"IDAT", zlib.compress(raw, 3)) + ch(b"IEND", b""))


def confine(cpus):
    """preexec_fn: keep a game on these CPUs. The engine pins its threads itself, so sched_setaffinity is made to fail (seccomp, EPERM)."""
    def f():
        os.sched_setaffinity(0, cpus); libc = ctypes.CDLL(None, use_errno=True)
        code = struct.pack("<" + "HBBI" * 4, 0x20, 0, 0, 0, 0x15, 0, 1, 122, 0x06, 0, 0, 0x00050001, 0x06, 0, 0, 0x7FFF0000)      # nr == 122 (aarch64) ? ERRNO | EPERM : ALLOW
        buf = ctypes.create_string_buffer(code); prog = struct.pack("<H6xQ", 4, ctypes.addressof(buf))
        libc.prctl(38, 1, 0, 0, 0); libc.prctl(22, 2, ctypes.c_char_p(prog), 0, 0)
    return f


class PulseSink:
    """Just enough of a PulseAudio server to accept one playback stream and record it (`--audio-socket`).

    It plays back in real time like a sound card would: `pcm()` is what a listener has heard so far (int16, L/R)."""
    def __init__(self, path, target=6144):
        self.path, self.target = path, target
        self.data, self.t0, self.err, self.hello, self.underruns, self.stop = bytearray(), None, None, [], 0, False
        self.srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM); self.srv.bind(path); self.srv.listen(1); self.srv.settimeout(.2); self.c = None
        self.th = threading.Thread(target=self._run, daemon=True); self.th.start()

    @staticmethod
    def _u(*v): return b"".join(b"L" + struct.pack(">I", x & 0xFFFFFFFF) for x in v)
    def _ctl(self, body): self.c.sendall(struct.pack(">5I", len(body), 0xFFFFFFFF, 0, 0, 0) + body)

    def _exact(self, n):
        d = b""
        while len(d) < n:
            try: r = self.c.recv(n - len(d))
            except socket.timeout:
                if self.stop: raise EOFError
                self._feed(); continue
            if not r: raise EOFError
            d += r
        return d

    def _feed(self):
        """Hand out credit as the virtual sound card consumes the queue."""
        if self.t0 is None: return
        played = int((time.perf_counter() - self.t0) * 48000) * 4
        if played > self.asked: self.underruns += len(self.data) >= self.target and played > len(self.data)
        want = (played + self.target - self.asked) // 2048 * 2048
        if want > 0: self.asked += want; self._ctl(self._u(61, -1, 0, want))

    def _run(self):
        try:
            while self.c is None:
                try: self.c, _ = self.srv.accept()
                except socket.timeout:
                    if self.stop: return
            self.c.settimeout(.002)
            while not self.stop:
                ln, ch, hi, lo, fl = struct.unpack(">5I", self._exact(20)); body = self._exact(ln)
                if ch == 0xFFFFFFFF:
                    cmd, tag = struct.unpack(">xIxI", body[:10]); self.hello.append((cmd, body))
                    if cmd == 8: self._ctl(self._u(2, tag, 35))
                    elif cmd == 9: self._ctl(self._u(2, tag, 1))
                    elif cmd == 3: self.asked = self.target; self.t0 = time.perf_counter(); self._ctl(self._u(2, tag, 0, 7, self.target))
                    else: raise ValueError(f"unexpected command {cmd}")
                else:
                    assert (ch, hi, lo, fl) == (0, 0, 0, 0) and ln <= self.asked - len(self.data), f"bad block {(ln, ch, hi, lo, fl)}"
                    self.data += body
                self._feed()
        except (EOFError, ConnectionError, OSError): pass
        except Exception as e: self.err = repr(e)

    def pcm(self): return np.frombuffer(bytes(self.data[:len(self.data) // 4 * 4]), "<i2").reshape(-1, 2)

    def wav(self, path):
        import wave
        with wave.open(path, "wb") as w: w.setnchannels(2); w.setsampwidth(2); w.setframerate(48000); w.writeframes(self.pcm().tobytes())
        return path

    def close(self): self.stop = True; self.th.join(2); self.srv.close(); self.c and self.c.close(); os.unlink(self.path)      # only ever the socket it made itself


class Game:
    def __init__(self, binary=os.environ.get("NEON3D_BIN", "build/neon3d_m1_obj"), res=(1280, 720), hz=60.0, scene=None, extra=(), threads=17, audio=True, cpus=None):
        self.res, self.hz = res, hz; self.ecs = "--ecs" in (scene or SCENE)
        self.dir = tempfile.mkdtemp(prefix="wl_")
        self.sock_path = os.path.join(self.dir, "wl")
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM); srv.bind(self.sock_path); srv.listen(1)
        cmd = [os.path.join(ROOT, binary) if not os.path.isabs(binary) else binary] + (scene or SCENE)
        cmd += ["--res", f"{res[0]}x{res[1]}", "-j", str(threads), "--wl-socket", self.sock_path, *extra]
        self.sink = PulseSink(os.path.join(self.dir, "pulse")) if audio else None               # never the speakers of whoever runs the tests
        cmd += ["--audio-socket", self.sink.path] if audio else ["--no-audio"]
        self.p = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, preexec_fn=confine(cpus) if cpus else None)
        srv.settimeout(20); self.c, _ = srv.accept(); srv.close(); self.c.setblocking(False)
        self.rx, self.fds, self.ifc, self.bufs = b"", [], {1: "wl_display"}, {}
        self.pool = self.att = None; self.cb = None; self.committed = False; self.serial = 1
        self.names = ["wl_compositor", "wl_shm", "xdg_wm_base", "wp_viewporter", "wl_seat",
                      "zwp_relative_pointer_manager_v1", "zwp_pointer_constraints_v1"]
        self.frames, self.cpu_ms, self.held = 0, [], set()
        self.title = ""; self.t_done = time.perf_counter(); self.base = None; self.hooks = []
        self.next_t = time.perf_counter(); self.mfd = None
        self.step(); self.step()

    # --- wire protocol -------------------------------------------------------------------
    def _send(self, obj, op, payload=b""):
        self.c.setblocking(True); self.c.sendall(struct.pack("<IHH", obj, op, 8 + len(payload)) + payload); self.c.setblocking(False)

    @staticmethod
    def _str(s):
        d = s.encode() + b"\0"; return struct.pack("<I", len(d)) + d + b"\0" * (-len(d) % 4)

    def _pump(self, timeout):
        r, _, _ = select.select([self.c], [], [], timeout)
        if not r: return False
        try: data, anc, _, _ = self.c.recvmsg(65536, socket.CMSG_LEN(64))
        except BlockingIOError: return False
        except ConnectionResetError: data, anc = b"", []
        if not data: raise RuntimeError(f"game closed the connection (exit={self.p.poll()})")
        for lv, ty, d in anc:
            if ty == socket.SCM_RIGHTS: a = array.array("i"); a.frombytes(d[:len(d) // 4 * 4]); self.fds += list(a)
        self.rx += data
        while len(self.rx) >= 8:
            obj, op, ln = struct.unpack_from("<IHH", self.rx)
            if len(self.rx) < ln: break
            msg, self.rx = self.rx[8:ln], self.rx[ln:]
            self._req(obj, op, msg)
        return True

    def _req(self, obj, op, m):
        u = lambda i: struct.unpack_from("<I", m, i * 4)[0]
        k = self.ifc.get(obj)
        if k == "wl_display":
            if op == 1:
                self.ifc[u(0)] = "wl_registry"
                for i, n in enumerate(self.names, 1): self._send(u(0), 0, struct.pack("<I", i) + self._str(n) + struct.pack("<I", 7))
            elif op == 0: self._send(u(0), 0, struct.pack("<I", 0))
        elif k == "wl_registry":
            n = u(1); self.ifc[struct.unpack_from("<I", m, 8 + (n + 3) // 4 * 4 + 4)[0]] = self.names[u(0) - 1]
        elif k == "wl_shm" and op == 0:
            if self.pool: self.pool.close()
            fd = self.fds.pop(0); self.pool = mmap.mmap(fd, u(1), prot=mmap.PROT_READ); os.close(fd); self.ifc[u(0)] = "wl_shm_pool"
        elif k == "wl_shm_pool" and op == 0:
            self.bufs[u(0)] = struct.unpack_from("<4i", m, 4); self.ifc[u(0)] = "wl_buffer"
        elif k == "wl_compositor" and op == 0: self.ifc[u(0)] = "wl_surface"
        elif k == "xdg_wm_base" and op == 2: self.ifc[u(0)] = "xdg_surface"; self.xs = u(0)
        elif k == "xdg_surface" and op == 1: self.ifc[u(0)] = "xdg_toplevel"; self.tl = u(0)
        elif k == "xdg_toplevel" and op == 2: self.title = m[4:4 + u(0) - 1].decode(errors="replace")
        elif k == "wp_viewporter" and op == 1: self.ifc[u(0)] = "wp_viewport"
        elif k == "wl_seat": self.ifc[u(0)] = ("wl_pointer", "wl_keyboard")[op]; setattr(self, ("ptr", "kbd")[op], u(0))
        elif k == "zwp_relative_pointer_manager_v1" and op == 1: self.ifc[u(0)] = "relptr"; self.rel = u(0)
        elif k == "wl_surface":
            if op == 1: self.att = u(0)
            elif op == 3: self.cb = u(0)
            elif op == 6:
                if self.att is None: self._configure(0, 0)
                else: self.committed = True; self.shown = self.att; self.bufs_at = self.bufs.get(self.att)

    def _configure(self, w, h):
        self._send(self.tl, 0, struct.pack("<iiI", w, h, 0)); self.serial += 1; self._send(self.xs, 0, struct.pack("<I", self.serial))

    # --- stepping ------------------------------------------------------------------------
    def step(self):
        """Present one frame: release the pending vblank callback, wait for the next commit."""
        now = time.perf_counter()
        if self.hz and self.next_t > now: time.sleep(self.next_t - now)
        self.next_t = max(self.next_t + (1.0 / self.hz if self.hz else 0), time.perf_counter())
        self.committed = False; t0 = time.perf_counter()
        if self.cb: cb, self.cb = self.cb, None; self._send(cb, 0, struct.pack("<I", int(t0 * 1000) & 0xFFFFFFFF))
        while not self.committed:
            if not self._pump(5.0): raise RuntimeError(f"no frame within 5 s (hang) after frame {self.frames}; exit={self.p.poll()}")
        self.cpu_ms.append((time.perf_counter() - t0) * 1e3); self.frames += 1
        for h in self.hooks: h(self)

    def run(self, secs, keys="", each=None):
        ks = [k for k in (keys.split("+") if "+" in keys or keys in KEYS else list(keys)) if k]
        for k in ks: self.key(k, 1)
        for i in range(max(1, round(secs * (self.hz or 60)))):
            if each: each(self, i)
            self.step()
        for k in ks: self.key(k, 0)

    def key(self, k, down):
        self.serial += 1; self._send(self.kbd, 3, struct.pack("<4I", self.serial, 0, KEYS.get(k, k), down))
        (self.held.add if down else self.held.discard)(k)

    def tap(self, k): self.key(k, 1); self.step(); self.key(k, 0); self.step()

    def mouse(self, dx, dy):
        self._send(self.rel, 0, struct.pack("<2I4i", 0, 0, *(int(round(v * 256)) for v in (dx, dy, dx, dy))))

    def button(self, down, b=BTN_LEFT): self.serial += 1; self._send(self.ptr, 3, struct.pack("<4I", self.serial, 0, b, down))
    def click(self): self.button(1); self.step(); self.button(0)

    def look_to(self, yaw, pitch, tries=8):
        """Closed loop, like a hand on a mouse: the game may scale sensitivity (aiming) or kick the view."""
        for _ in range(tries):
            _, _, _, cy, cp = self.player(); d = (yaw - cy + math.pi) % (2 * math.pi) - math.pi
            if abs(d) + abs(pitch - cp) < 6e-4: return
            self.mouse(d / 0.0022, (pitch - cp) / 0.0022); self.step()

    def look_at(self, x, y, z, lead=0):
        px, py, pz, _, _ = self.player(); dx, dy, dz = x - px, y - py, z - pz
        self.look_to(math.atan2(dx, dz), -math.atan2(dy, math.hypot(dx, dz)))

    def _grid(self, cell=.12, r=.34):
        """Walkable cells of the hall from the live static colliders between knee and head height."""
        e = self.ents(); lo, hi = -1.05, .35; W, D = int(16 / cell), int(36 / cell); g = np.zeros((W, D), bool); g[[0, -1]] = True; g[:, [0, -1]] = True
        for p, h, q, f in zip(e["pos"], e["half"], e["rot"], e["flag"]):
            if p[1] - h[1] > hi or p[1] + h[1] < lo or p[1] < -5 or max(h[0], h[2]) > 40 or (f == 1 and min(h[0], h[2]) < .12): continue
            c = abs(1 - 2 * (q[1] ** 2 + q[2] ** 2)); s_ = math.sqrt(max(0, 1 - c * c)); hx, hz = h[0] * c + h[2] * s_ + r, h[0] * s_ + h[2] * c + r
            a, b, c0, d = (int((v + o) / cell) for v, o in ((p[0] - hx, 8), (p[0] + hx, 8), (p[2] - hz, 4), (p[2] + hz, 4))); g[max(a, 0):max(b + 1, 0), max(c0, 0):max(d + 1, 0)] = True
        return g

    def walk_to(self, x, z, tol=0.25, timeout=8.0, sprint=False, cell=.12):
        """Walk to a floor position holding W, round whatever stands in the way; returns False when blocked or timed out."""
        px, _, pz, _, _ = self.player(); g = self._grid(cell); ij = lambda a, b: (int((a + 8) / cell), int((b + 4) / cell)); s, t = ij(px, pz), ij(x, z)
        free = np.argwhere(~g); near = lambda c: tuple(free[((free - np.array(c)) ** 2).sum(1).argmin()]); t2, s2 = near(t), near(s); prev, q = {t2: None}, [t2]
        for c in q:                                                        # breadth-first from the goal
            if c == s2: break
            for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
                n = (c[0] + dx, c[1] + dz)
                if not g[n] and n not in prev and not (dx and dz and (g[c[0] + dx, c[1]] or g[c[0], c[1] + dz])): prev[n] = c; q.append(n)
        path, c = [], s2
        while c is not None and c in prev: path.append((c[0] * cell - 8 + cell / 2, c[1] * cell - 4 + cell / 2)); c = prev[c]
        path = path[3::4] + [(x, z)]; k = 0
        for _ in range(int(timeout * 60)):
            px, _, pz, _, cp = self.player()
            while k < len(path) - 1 and math.hypot(path[k][0] - px, path[k][1] - pz) < .30: k += 1
            if math.hypot(x - px, z - pz) < tol: break
            f0 = self.frames; self.look_to(math.atan2(path[k][0] - px, path[k][1] - pz), cp * 0.8, 1); self.frames == f0 and self.step()
            if "W" not in self.held: self.key("W", 1)
            if sprint and "SHIFT" not in self.held: self.key("SHIFT", 1)
        for k_ in ("W", "SHIFT"):
            if k_ in self.held: self.key(k_, 0)
        self.step(); px, _, pz, _, _ = self.player(); return math.hypot(x - px, z - pz) < tol + .15

    # --- pixels --------------------------------------------------------------------------
    def rgb(self):
        off, w, h, st = self.bufs_at
        a = np.frombuffer(self.pool, np.uint8, st * h, off).reshape(h, st // 4, 4)[:, :w, 2::-1]
        return a.copy()

    def png(self, path): write_png(path, self.rgb()); return path

    # --- world state (read-only peeks into the arena) ------------------------------------
    def _at(self, addr, f): v = struct.unpack("<" + f, os.pread(self.mfd, struct.calcsize("<" + f), addr)); return v if len(v) > 1 else v[0]

    def arenas(self):
        """Every address where the arena could start: neighbouring mappings are joined first, because it has two page sizes."""
        runs = []
        for l in open(f"/proc/{self.p.pid}/maps"):
            a, b = (int(x, 16) for x in l.split()[0].split("-"))
            if runs and runs[-1][1] == a: runs[-1][1] = b
            else: runs.append([a, b])
        return (a for lo, hi in runs for a in range(lo, hi - ARENA + 1, 4096))

    def rd(self, off, n):
        if self.mfd is None:
            self.mfd = os.open(f"/proc/{self.p.pid}/mem", os.O_RDONLY)
            for a in self.arenas():
                if self.ecs: ok = self._at(a + OFF_ECS_HDR, "I") in range(1, 257) and self._at(a + OFF_ECS_HDR + 12, "f") == -1.25
                else: ok = self._at(a + OFF_STATE + 0x178, "2I") == self.res                  # no physics world to look for: frame size in the state block
                if ok: self.base = a; break
        return os.pread(self.mfd, n, self.base + off)

    def f32(self, off, n=1): v = struct.unpack(f"<{n}f", self.rd(off, 4 * n)); return v if n > 1 else v[0]
    def u32(self, off, n=1): v = struct.unpack(f"<{n}I", self.rd(off, 4 * n)); return v if n > 1 else v[0]
    def st(self, off): return self.f32(OFF_STATE + off)
    def stu(self, off): return self.u32(OFF_STATE + off)
    def player(self): x, y, z = self.f32(OFF_STATE + 0x3A0, 3); yaw, pitch = self.f32(OFF_STATE + 0x2A0, 2); return x, y, z, yaw, pitch
    def score(self): return self.stu(0x67C)
    def n_ent(self): return self.u32(OFF_ECS_HDR)

    def ents(self):
        n = self.n_ent(); g = lambda o, c: np.frombuffer(self.rd(OFF_ECS_COMP + o, 256 * 4 * c), np.float32).reshape(256, c)[:n]
        mf = np.frombuffer(self.rd(OFF_ECS_COMP, 256 * 8), np.uint32).reshape(256, 2)[:n]
        return dict(mask=mf[:, 0], flag=mf[:, 1], pos=g(0x1000, 4)[:, :3], rot=g(0x2000, 4), vel=g(0x5000, 4), ang=g(0x6000, 4), half=g(0x8000, 4))

    def ent(self, i): e = self.ents(); return {k: v[i] for k, v in e.items()}

    def close(self):
        for m in ([os.close, self.mfd],) if self.mfd is not None else (): m[0](m[1])
        self.mfd = None
        if self.p.poll() is None:
            try: self.key("ESC", 1); self.p.wait(3)
            except Exception: self.p.kill(); self.p.wait()
        self.exit = self.p.returncode
        if self.sink: self.sink.close()
        try: os.unlink(self.sock_path); os.rmdir(self.dir)
        except OSError: pass
        return self.exit

    def __enter__(self): return self
    def __exit__(self, *a): self.close()


def sheet(paths_or_arrays, cols, out, scale=2):
    """Contact sheet from equally sized frames (nearest downscale)."""
    im = [a[::scale, ::scale] for a in paths_or_arrays]; h, w, _ = im[0].shape
    rows = -(-len(im) // cols); o = np.zeros((rows * h, cols * w, 3), np.uint8)
    for i, a in enumerate(im): o[i // cols * h:(i // cols + 1) * h, i % cols * w:(i % cols + 1) * w] = a
    write_png(out, o); return out


if __name__ == "__main__":
    with Game() as g:
        g.run(0.5); print("player", g.player(), "entities", g.n_ent())
        g.run(1.0, "W"); print("after W", g.player()); g.look_at(1.36, -0.1, 3.28); g.click(); g.run(0.3)
        print("score", g.score(), "title", g.title, "ms p50 %.2f" % np.median(g.cpu_ms)); g.png(sys.argv[1] if len(sys.argv) > 1 else "frame.png")
    print("exit", g.exit)
