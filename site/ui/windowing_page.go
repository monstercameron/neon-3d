package ui

import (
	"context"
	"slices"
	"strings"

	"github.com/monstercameron/GoWebFrameWerks/h"
	"github.com/monstercameron/GoWebFrameWerks/router"
	"github.com/monstercameron/GoWebFrameWerks/rx"
	"github.com/monstercameron/GoWebFrameWidgets/kit"
	"github.com/monstercameron/GoWebFrameWidgets/widgets"
)

// WindowHookRow compares one OS windowing / input / presentation hook between
// native Linux Hyprland (Wayland wire protocol) and native Windows 11 ARM64 (Win32 + DWM).
type WindowHookRow struct {
	ID       string
	Domain   string
	Hook     string
	Hyprland string
	Windows  string
	Mechanism string
	Note     string
}

var windowHookRows = []WindowHookRow{
	{
		ID:        "wh01",
		Domain:    "Transport",
		Hook:      "Display IPC / Socket",
		Hyprland:  "socket(AF_UNIX, SOCK_STREAM) nr=198 + connect nr=203 -> /run/user/1000/wayland-1",
		Windows:   "In-process synthetic FD_WL_SOCK=250 intercepted in win32_syscall_dispatch",
		Mechanism: "ZERO-COPY BRIDGE",
		Note:      "Engine emits identical Wayland wire bytes on both OSes; Win32 parses TX in-process with zero kernel socket hop.",
	},
	{
		ID:        "wh02",
		Domain:    "ABI & Syscall",
		Hook:      "Syscall & Register Boundary",
		Hyprland:  "Direct Linux svc #0 (x8=nr, x0..x5=args); kernel preserves x19..x28, ignores x18",
		Windows:   "Patched bl win32_svc_tramp -> 800B Win32RegFrame + x18 TEB restore via g_teb_table[tid]",
		Mechanism: "TEB TRAMPOLINE",
		Note:      "Windows ARM64 reserves x18 as NtCurrentTeb(); trampoline derives tid=(sp-g_wpool_base)>>16 before calling Win32 C APIs.",
	},
	{
		ID:        "wh03",
		Domain:    "Window Lifecycle",
		Hook:      "Capability / Global Discovery",
		Hyprland:  "wl_display.get_registry(obj=1, op=1) + sync(op=0) -> Hyprland emits wl_registry.global",
		Windows:   "connect() nr=203 queues 7 synthetic globals + callback.done(3) directly into g_rx_buf",
		Mechanism: "WIRE EMULATION",
		Note:      "Advertises wl_compositor, wl_shm, xdg_wm_base, wp_viewporter, wl_seat, zwp_relative_pointer & zwp_pointer_constraints.",
	},
	{
		ID:        "wh04",
		Domain:    "Window Lifecycle",
		Hook:      "Window / Toplevel Creation",
		Hyprland:  "create_surface(12) -> get_xdg_surface(13) -> get_toplevel(14) -> initial wl_surface.commit",
		Windows:   "Lazy win32_ensure_window() on first commit: RegisterClassA + CreateWindowExA + ShowWindow",
		Mechanism: "NATIVE HWND",
		Note:      "Headless modes (--bench, --ppm) never hit wl_surface.commit, so zero HWND or GDI resources are created during benchmarks.",
	},
	{
		ID:        "wh05",
		Domain:    "Buffers & Present",
		Hook:      "Shared Framebuffer Backing",
		Hyprland:  "memfd_create('neon3d_fb') nr=279 + ftruncate nr=46 + mmap nr=222 + sendmsg(SCM_RIGHTS) nr=211",
		Windows:   "VirtualAlloc(MEM_COMMIT|MEM_RESERVE, PAGE_READWRITE) on mmap(fd=FD_WL_MEMFD=251)",
		Mechanism: "SHARED ADDRESS",
		Note:      "Hyprland needs SCM_RIGHTS ancillary FD-passing across processes; Win32 host shares the exact virtual address space.",
	},
	{
		ID:        "wh06",
		Domain:    "Buffers & Present",
		Hook:      "Triple-Buffer Swapchain",
		Hyprland:  "3x wl_shm_pool.create_buffer(obj=8, op=0) -> buf IDs 9,10,11 at idx*ST_SLOT_BYTES (XRGB8888)",
		Windows:   "wl_parse_tx records WlBufDesc g_wl_bufs[256] (id, offset, w, h, stride) + live destroy/resize",
		Mechanism: "3-SLOT RING",
		Note:      "Exact XRGB8888 pixel layout matches top-down 32bpp Win32 BI_RGB DIB (biHeight = -h) with zero channel swizzle!",
	},
	{
		ID:        "wh07",
		Domain:    "Buffers & Present",
		Hook:      "Frame Present / Scanout",
		Hyprland:  "1 batched sendto nr=206: attach(op=1) + damage_buffer(op=9) + frame(op=3) + commit(op=6)",
		Windows:   "wl_surface.commit -> GetDC + SetStretchBltMode(COLORONCOLOR) + StretchDIBits(SRCCOPY)",
		Mechanism: "DIRECT BLIT",
		Note:      "Hyprland uploads zero-copy from memfd into GPU scanout; Win32 blits straight from g_shm_base + bd->offset into DWM surface.",
	},
	{
		ID:        "wh08",
		Domain:    "VSync & Pacing",
		Hook:      "Refresh Synchronization",
		Hyprland:  "wl_surface.frame(12, op=3, new_id=cb) -> compositor sends wl_callback.done after vblank",
		Windows:   "Blocking recvfrom nr=207 calls DwmFlush(), pumps Win32 queue, then emits queue_wl_callback_done(cb)",
		Mechanism: "DWM VSYNC",
		Note:      "Supports both VSync-locked pacing (default) and --uncapped (skips wl_surface.frame / DwmFlush completely).",
	},
	{
		ID:        "wh09",
		Domain:    "DPI & Resize",
		Hook:      "HiDPI Scaling & Edge Fill",
		Hyprland:  "wp_viewporter(obj=15).set_destination(w, h) scales internal render buffer to logical surface",
		Windows:   "SetProcessDpiAwarenessContext(-4) Per-Monitor V2 + AdjustWindowRectExForDpi + WM_DPICHANGED",
		Mechanism: "PER-MONITOR V2",
		Note:      "Without Per-Monitor V2 DPI, 150%/175% Windows laptops DWM-upscaled and clipped the client surface; now fills edge-to-edge.",
	},
	{
		ID:        "wh10",
		Domain:    "DPI & Resize",
		Hook:      "Live Window Resize",
		Hyprland:  "Compositor sends xdg_toplevel.configure(14, op=0, w, h) + xdg_surface.configure(13, serial)",
		Windows:   "WM_SIZE caches (g_pending_cfg_w, g_pending_cfg_h) -> win32_pump_messages emits xdg configure",
		Mechanism: "LIVE REALLOC",
		Note:      "Engine receives identical configure packets on both platforms and dynamically resizes render/depth/TAA slabs.",
	},
	{
		ID:        "wh11",
		Domain:    "Keyboard & Mouse",
		Hook:      "Keyboard Scancodes & Focus",
		Hyprland:  "wl_seat.get_keyboard(17) -> native Linux evdev keycodes via wl_keyboard.key(op=3) + leave(op=2)",
		Windows:   "WM_KEYDOWN/KEYUP (filtering bit-30 repeat) -> vk_to_evdev() -> queue_wl_key; WM_KILLFOCUS -> leave",
		Mechanism: "EVDEV MAP",
		Note:      "Translates WASD, Shift/Ctrl, Space, Esc, 1-6, F5, Arrows into exact Linux evdev codes expected by the 98 KiB engine.",
	},
	{
		ID:        "wh12",
		Domain:    "Keyboard & Mouse",
		Hook:      "360° Raw FPS Mouse Look",
		Hyprland:  "zwp_relative_pointer_manager_v1(19)->(20) delivers unaccelerated 24.8 fixed (dx, dy) deltas",
		Windows:   "RegisterRawInputDevices(RIM_TYPEMOUSE) -> WM_INPUT GetRawInputData -> dx*256 synthetic op=0",
		Mechanism: "RAW INPUT",
		Note:      "Bypasses cursor acceleration and screen-edge clamping on both OSes with identical 24.8 fixed-point delta packets.",
	},
	{
		ID:        "wh13",
		Domain:    "Keyboard & Mouse",
		Hook:      "FPS Pointer Lock / Release",
		Hyprland:  "zwp_pointer_constraints_v1.lock_pointer(21, op=1, surface=12, pointer=18, lifetime=PERSISTENT)",
		Windows:   "set_mouse_lock(1): ClientToScreen + ClipCursor(&rect) + ShowCursor(FALSE); Esc/Alt/Tab unlocks",
		Mechanism: "CLIP CURSOR",
		Note:      "Re-clips automatically on WM_MOVE/WM_SIZE and cleanly releases cursor on WM_KILLFOCUS, Alt+Tab, Esc, or WM_CLOSE.",
	},
	{
		ID:        "wh14",
		Domain:    "Window Lifecycle",
		Hook:      "Dynamic HUD Title & Close",
		Hyprland:  "xdg_toplevel.set_title(14, op=2) sets FPS title; xdg_toplevel.close(14, op=1) exits cleanly",
		Windows:   "wl_parse_tx op=2 -> SetWindowTextA(g_hwnd, title); WM_CLOSE queues close + returns recvfrom EOF",
		Mechanism: "CLEAN EXIT",
		Note:      "Closing the Win32 window triggers the exact same clean_exit teardown path as Hyprland Super+Q.",
	},
	{
		ID:        "wh15",
		Domain:    "Audio Output",
		Hook:      "48 kHz 16-Voice Hybrid BGM + Ambience + SFX",
		Hyprland:  "Mixer (audio_mix_block) compiled into ELF64, but Linux ALSA/PipeWire output is not wired yet",
		Windows:   "Auto-loads 14 ElevenLabs WAVs (tactical BGM, ambience, room FX, action SFX) -> winmm waveOut (4x 512f)",
		Mechanism: "WIN32 WAVEOUT",
		Note:      "4.5 KiB bare-metal AArch64 audio mixer runs at 1.46 us/512f (7,306x real time, 0.014% CPU) with Lua 3D shell casing physics; live audio currently outputs on Windows only.",
	},
}

// Inline SVG 1: Side-by-Side Architecture Blueprint (Hyprland Wayland vs Windows 11 ARM64 Win32)
func windowingArchSVG() h.Node {
	return h.Div(
		infographicBoxStyle.Sheet(),
		h.Svg(
			svgFullStyle.Sheet(),
			h.ViewBox("0 0 1160 520"),
			h.Attr("role", "img"),
			h.Attr("aria-label", "Hyprland Wayland vs Windows 11 Win32 Windowing Hook Architecture"),

			// Title bar
			svgMono(16, 22, "HOW ONE 98 KiB AARCH64 ENGINE BINARY HOOKS INTO BOTH HYPRLAND (WAYLAND) AND WINDOWS 11 (WIN32)", "var(--fw-muted)", 11, "start"),

			// Top shared Engine Box
			svgBox(260, 38, 640, 62, "var(--fw-surface-elev)", "var(--fw-blue)", 8),
			svgTxt(580, 63, "Shared 98 KiB Bare-Metal AArch64 Engine Core (Wayland Wire Emitter)", "var(--fw-fg)", 14, "700", "middle"),
			svgMono(580, 84, "wl_init() · wl_present_frame() · wl_recv_dispatch() · XRGB8888 Triple-Buffer Ring · 0 C/UI Libraries", "var(--fw-blue)", 11, "middle"),

			// Branch arrows down to Left (Hyprland) and Right (Windows)
			h.Line(h.Attr("x1", "420"), h.Attr("y1", "100"), h.Attr("x2", "290"), h.Attr("y2", "134"), h.Attr("stroke", "var(--fw-emerald)"), h.Attr("stroke-width", "2")),
			h.Line(h.Attr("x1", "740"), h.Attr("y1", "100"), h.Attr("x2", "870"), h.Attr("y2", "134"), h.Attr("stroke", "var(--fw-amber)"), h.Attr("stroke-width", "2")),

			// LEFT COLUMN: HYPRLAND / WAYLAND (Linux)
			svgBox(20, 136, 540, 368, "var(--fw-surface)", "var(--fw-emerald)", 10),
			svgTxt(40, 162, "LINUX · HYPRLAND WAYLAND (DIRECT KERNEL IPC)", "var(--fw-emerald)", 13, "700", "start"),
			svgMono(542, 162, "6.2 KiB ELF64 · 0 libc", "var(--fw-muted)", 11, "end"),

			// Left Step 1
			svgBox(38, 178, 504, 62, "var(--fw-surface-elev)", "var(--fw-border)", 6),
			svgTxt(52, 198, "1. Raw Linux svc #0 -> AF_UNIX Socket (/run/user/1000/wayland-1)", "var(--fw-fg)", 12, "600", "start"),
			svgMono(52, 216, "nr=198 socket · nr=203 connect · nr=206 sendto · nr=207 recvfrom", "var(--fw-muted)", 10, "start"),
			svgMono(52, 231, "wl_display(1).get_registry(2) -> binds compositor(4), shm(5), xdg(6), vp(7), seat(16)", "var(--fw-emerald)", 10, "start"),
			svgDownArrow(290, 240, 256, "var(--fw-emerald)"),

			// Left Step 2
			svgBox(38, 258, 504, 64, "var(--fw-surface-elev)", "var(--fw-border)", 6),
			svgTxt(52, 278, "2. Zero-Copy Shared Memory via memfd_create + SCM_RIGHTS", "var(--fw-fg)", 12, "600", "start"),
			svgMono(52, 296, "nr=279 memfd_create('neon3d_fb') -> nr=46 ftruncate -> nr=222 mmap(MAP_SHARED)", "var(--fw-muted)", 10, "start"),
			svgMono(52, 311, "nr=211 sendmsg(cmsg SOL_SOCKET/SCM_RIGHTS) passes FD -> 3x wl_buffer (9,10,11)", "var(--fw-emerald)", 10, "start"),
			svgDownArrow(290, 322, 338, "var(--fw-emerald)"),

			// Left Step 3
			svgBox(38, 340, 504, 66, "var(--fw-surface-elev)", "var(--fw-border)", 6),
			svgTxt(52, 360, "3. Atomic Surface Present, wp_viewporter & VSync Callback", "var(--fw-fg)", 12, "600", "start"),
			svgMono(52, 378, "1 sendto batch: attach(op=1) + damage_buffer(op=9) + frame(op=3) + commit(op=6)", "var(--fw-muted)", 10, "start"),
			svgMono(52, 393, "wp_viewporter(15).set_destination(W,H) · Hyprland fires wl_callback.done on vblank", "var(--fw-emerald)", 10, "start"),
			svgDownArrow(290, 406, 422, "var(--fw-emerald)"),

			// Left Step 4
			svgBox(38, 424, 504, 64, "var(--fw-surface-elev)", "var(--fw-emerald)", 6),
			svgTxt(52, 444, "4. Native Hyprland Input & Compositor Scanout", "var(--fw-fg)", 12, "600", "start"),
			svgMono(52, 462, "wl_keyboard(17) evdev · zwp_relative_pointer(20) 24.8 dx/dy · lock_pointer(22)", "var(--fw-muted)", 10, "start"),
			svgMono(52, 477, "Hyprland DRM/KMS GPU scanout directly from shared memfd pages (zero CPU blit)", "var(--fw-emerald)", 10, "start"),

			// RIGHT COLUMN: WINDOWS 11 ARM64 (Win32 + DWM)
			svgBox(600, 136, 540, 368, "var(--fw-surface)", "var(--fw-amber)", 10),
			svgTxt(620, 162, "WINDOWS 11 ARM64 · WIN32 + DWM WIRE BRIDGE", "var(--fw-amber)", 13, "700", "start"),
			svgMono(1122, 162, "syscall_tramp.S + neon3d_win32.c", "var(--fw-muted)", 11, "end"),

			// Right Step 1
			svgBox(618, 178, 504, 62, "var(--fw-surface-elev)", "var(--fw-border)", 6),
			svgTxt(632, 198, "1. Patched bl win32_svc_tramp -> 800B Register Frame + x18 TEB Restore", "var(--fw-fg)", 12, "600", "start"),
			svgMono(632, 216, "Saves x0..x30 + q0..q31 + FPCR -> derives tid=(sp-g_wpool)>>16 -> ldr x18,[teb]", "var(--fw-muted)", 10, "start"),
			svgMono(632, 231, "Calls C win32_syscall_dispatch(): nr=198/203/206/207/211/220/222/279/900", "var(--fw-amber)", 10, "start"),
			svgDownArrow(870, 240, 256, "var(--fw-amber)"),

			// Right Step 2
			svgBox(618, 258, 504, 64, "var(--fw-surface-elev)", "var(--fw-border)", 6),
			svgTxt(632, 278, "2. In-Process Wayland Wire Parser (wl_parse_tx) & VirtualAlloc Slab", "var(--fw-fg)", 12, "600", "start"),
			svgMono(632, 296, "nr=222 mmap(FD_WL_MEMFD) -> VirtualAlloc(PAGE_READWRITE) shared directly with host", "var(--fw-muted)", 10, "start"),
			svgMono(632, 311, "create_buffer -> WlBufDesc[256] · first commit -> CreateWindowExA (Per-Monitor V2)", "var(--fw-amber)", 10, "start"),
			svgDownArrow(870, 322, 338, "var(--fw-amber)"),

			// Right Step 3
			svgBox(618, 340, 504, 66, "var(--fw-surface-elev)", "var(--fw-border)", 6),
			svgTxt(632, 360, "3. StretchDIBits(XRGB8888) Present & DwmFlush() VSync Pacing", "var(--fw-fg)", 12, "600", "start"),
			svgMono(632, 378, "wl_surface.commit -> GetDC + StretchDIBits(biHeight=-h, BI_RGB 32bpp, SRCCOPY)", "var(--fw-muted)", 10, "start"),
			svgMono(632, 393, "Blocking recvfrom -> DwmFlush() + PeekMessageA pump -> synthetic wl_callback.done", "var(--fw-amber)", 10, "start"),
			svgDownArrow(870, 406, 422, "var(--fw-amber)"),

			// Right Step 4
			svgBox(618, 424, 504, 64, "var(--fw-surface-elev)", "var(--fw-amber)", 6),
			svgTxt(632, 444, "4. Win32 Raw Input, Per-Monitor V2 DPI & DWM Composition", "var(--fw-fg)", 12, "600", "start"),
			svgMono(632, 462, "WM_INPUT (GetRawInputData) -> 24.8 dx/dy · ClipCursor · WM_DPICHANGED -> SetWindowPos", "var(--fw-muted)", 10, "start"),
			svgMono(632, 477, "WM_SIZE/WM_KEYDOWN synthesize xdg_configure & wl_keyboard into g_rx_buf -> DWM", "var(--fw-amber)", 10, "start"),
		),
	)
}

// Inline SVG 2: ARM64 x18 TEB Syscall Trampoline & Register Frame Anatomy (0x320 bytes)
func tebTrampolineSVG() h.Node {
	return h.Div(
		infographicBoxStyle.Sheet(),
		h.Svg(
			svgFullStyle.Sheet(),
			h.ViewBox("0 0 1160 220"),
			h.Attr("role", "img"),
			h.Attr("aria-label", "Windows ARM64 x18 TEB Restoration and 800-Byte Win32RegFrame Layout"),

			svgMono(16, 22, "WHY WINDOWS ARM64 NEEDS AN 800-BYTE SAVED-REGISTER FRAME IN win32/syscall_tramp.S", "var(--fw-muted)", 11, "start"),

			// Step 1
			svgBox(18, 42, 230, 128, "var(--fw-surface-elev)", "var(--fw-blue)", 8),
			svgTxt(34, 66, "Engine Blob (build_win32.py)", "var(--fw-blue)", 12, "700", "start"),
			svgMono(34, 88, "Replaces every `svc #0` with:", "var(--fw-muted)", 10, "start"),
			svgMono(34, 106, "stp x29, x30, [sp, #-16]!", "var(--fw-fg)", 10, "start"),
			svgMono(34, 122, "bl  win32_svc_tramp", "var(--fw-fg)", 10, "start"),
			svgMono(34, 138, "ldp x29, x30, [sp], #16", "var(--fw-fg)", 10, "start"),
			svgMono(34, 156, "x18 may hold engine scratch!", "var(--fw-amber)", 10, "start"),
			svgArrow(248, 106, 282, 106, "var(--fw-blue)"),

			// Step 2: 800-byte Win32RegFrame
			svgBox(284, 42, 310, 128, "var(--fw-surface-elev)", "var(--fw-amber)", 8),
			svgTxt(300, 66, "Win32RegFrame (0x320 = 800 B)", "var(--fw-amber)", 12, "700", "start"),
			svgBox(300, 78, 86, 76, "rgba(37,99,235,0.18)", "var(--fw-blue)", 4),
			svgMono(343, 108, "0x000..0x0FF", "var(--fw-fg)", 9, "middle"),
			svgMono(343, 124, "x0..x31", "var(--fw-blue)", 10, "middle"),
			svgMono(343, 140, "(256 B)", "var(--fw-muted)", 9, "middle"),
			svgBox(394, 78, 110, 76, "rgba(16,185,129,0.18)", "var(--fw-emerald)", 4),
			svgMono(449, 108, "0x100..0x2FF", "var(--fw-fg)", 9, "middle"),
			svgMono(449, 124, "q0..q31", "var(--fw-emerald)", 10, "middle"),
			svgMono(449, 140, "(512 B SIMD)", "var(--fw-muted)", 9, "middle"),
			svgBox(512, 78, 68, 76, "rgba(245,158,11,0.18)", "var(--fw-amber)", 4),
			svgMono(546, 108, "0x300", "var(--fw-fg)", 9, "middle"),
			svgMono(546, 124, "FPCR", "var(--fw-amber)", 10, "middle"),
			svgMono(546, 140, "(16 B)", "var(--fw-muted)", 9, "middle"),
			svgArrow(594, 106, 628, 106, "var(--fw-amber)"),

			// Step 3: Lockless SP -> TID -> x18 TEB Restore
			svgBox(630, 42, 260, 128, "var(--fw-surface-elev)", "var(--fw-emerald)", 8),
			svgTxt(646, 66, "Lockless x18 TEB Recovery", "var(--fw-emerald)", 12, "700", "start"),
			svgMono(646, 88, "sub x11, sp, g_wpool_base", "var(--fw-fg)", 10, "start"),
			svgMono(646, 104, "cmp x11, #(32 * 64 KiB)", "var(--fw-fg)", 10, "start"),
			svgMono(646, 120, "lsr x11, x11, #16   // tid", "var(--fw-fg)", 10, "start"),
			svgMono(646, 136, "ldr x18, [g_teb_table, x11<<3]", "var(--fw-emerald)", 10, "start"),
			svgMono(646, 156, "Safe for user32/gdi32/ntdll!", "var(--fw-muted)", 10, "start"),
			svgArrow(890, 106, 924, 106, "var(--fw-emerald)"),

			// Step 4: C Win32 Dispatcher & Restore
			svgBox(926, 42, 216, 128, "var(--fw-surface-elev)", "var(--fw-border)", 8),
			svgTxt(942, 66, "C Win32 Dispatch & Return", "var(--fw-fg)", 12, "700", "start"),
			svgMono(942, 88, "bl win32_syscall_dispatch", "var(--fw-fg)", 10, "start"),
			svgMono(942, 106, "f->x[0] = syscall_ret", "var(--fw-blue)", 10, "start"),
			svgMono(942, 124, "Restores FPCR + q0..q31", "var(--fw-muted)", 10, "start"),
			svgMono(942, 140, "+ x0..x30 (incl. eng x18)", "var(--fw-muted)", 10, "start"),
			svgMono(942, 156, "Zero register clobbers!", "var(--fw-emerald)", 10, "start"),

			svgMono(16, 198, "KEY INSIGHT: Linux AArch64 uses x18 freely as a scratch GPR; Windows ARM64 crashes inside ntdll.dll if x18 != NtCurrentTeb(). Deriving tid from sp restores x18 in 8 insns with zero TLS/locks.", "var(--fw-muted)", 11, "start"),
		),
	)
}

func windowingPage(ctx context.Context, rc *router.Context) h.Node {
	hookRowsSig := rx.NewEqual(windowHookRows, slices.Equal[[]WindowHookRow])
	codeTabSig := rx.New("hyprland")

	body := widgets.Container(ctx, widgets.ContainerOpts{
		Tag: "main",
		Fit: widgets.FitWide,
		Body: func(ctx context.Context) h.Node {
			return widgets.Stack(ctx, widgets.StackOpts{
				Gap: widgets.GapXL,
				Items: []func(context.Context) h.Node{
					windowingHeaderSection,
					windowingStatStrip,
					windowingBlueprintSection,
					func(ctx context.Context) h.Node {
						return windowingTableSection(ctx, hookRowsSig)
					},
					func(ctx context.Context) h.Node {
						return windowingCodeSection(ctx, codeTabSig)
					},
					windowingWarStoriesSection,
				},
			})
		},
	})
	return pageShell(ctx, rc, "windowing", "Hyprland Wayland vs Windows 11 Win32 Windowing Hooks · NEON-3D", body)
}

func windowingHeaderSection(ctx context.Context) h.Node {
	return h.Section(
		sectionPadStyle.Sheet(),
		widgets.PageHeader(ctx, widgets.PageHeaderOpts{
			Eyebrow:      kit.Lit("OS DISPLAY & INPUT ARCHITECTURE · HYPRLAND WAYLAND VS WINDOWS 11 WIN32"),
			Title:        kit.Lit("Hooking Bare AArch64 Machine Code into a Window: Hyprland vs Windows 11"),
			Lead:         kit.Lit("NEON-3D ships zero third-party windowing libraries — no SDL, no GLFW, no winit, and no libwayland-client. On Linux/Hyprland, the 101.4 KiB pure-zerolang ELF64 binary talks binary Wayland wire packets straight over an AF_UNIX socket with zero C/libc. On Windows 11 ARM64, a Clang-compiled ~1,500-line Win32 C host bridge (win32/neon3d_win32.c) plus an AArch64 assembly syscall trampoline (win32/syscall_tramp.S, saving an 800-byte Win32RegFrame and restoring x18 TEB) intercepts those exact Wayland packets and translates them live into native Win32, Raw Input, Per-Monitor V2 DPI, DWM, and winmm waveOut audio calls."),
			HeadingLevel: 1,
			Actions: []widgets.Action{
				{ID: "win-to-arch", Label: kit.Lit("Engine uArch Infographic"), Href: "/architecture", Variant: kit.Primary},
				{ID: "win-to-n1x", Label: kit.Lit("N1X 20-Core uArch"), Href: "/n1x", Variant: kit.Outline},
				{ID: "win-to-oryon", Label: kit.Lit("Oryon 18-Core uArch"), Href: "/uarch", Variant: kit.Outline},
			},
		}),
	)
}

func windowingStatStrip(ctx context.Context) h.Node {
	return widgets.StatGrid(ctx, widgets.StatGridOpts{
		Label:   kit.Lit("Windowing bridge metrics"),
		Columns: 4,
		Strip:   true,
		Items: []widgets.StatItem{
			{Kind: kit.Lit("HYPRLAND IPC"), Label: kit.Lit("Direct Wayland Wire Code"), Value: kit.Lit("6.2"), Unit: kit.Lit("KiB"), Note: kit.Lit("Zero libwayland · 6 Linux syscalls + SCM_RIGHTS memfd")},
			{Kind: kit.Lit("WIN32 BRIDGE"), Label: kit.Lit("Full AArch64 Reg Frame"), Value: kit.Lit("800"), Unit: kit.Lit("Bytes"), Note: kit.Lit("Saves x0..x30 + q0..q31 + FPCR & restores x18 TEB")},
			{Kind: kit.Lit("PIXEL FORMAT"), Label: kit.Lit("Zero-Swizzle Framebuffer"), Value: kit.Lit("XRGB8888"), Unit: kit.Lit("32 bpp"), Note: kit.Lit("Matches Wayland wl_shm format 1 & Win32 top-down DIB")},
			{Kind: kit.Lit("DPI & INPUT"), Label: kit.Lit("Raw Mouse + Scaling"), Value: kit.Lit("PMv2 / 24.8"), Unit: kit.Lit("DPI · Fix"), Note: kit.Lit("Per-Monitor V2 edge fill + 360° WM_INPUT / zwp_relptr")},
		},
	})
}

func windowingBlueprintSection(ctx context.Context) h.Node {
	return h.Section(
		sectionPadStyle.Sheet(),
		widgets.Stack(ctx, widgets.StackOpts{
			Gap: widgets.GapLG,
			Items: []func(context.Context) h.Node{
				func(ctx context.Context) h.Node {
					return widgets.PageHeader(ctx, widgets.PageHeaderOpts{
						Eyebrow:      kit.Lit("01 · SIDE-BY-SIDE DISPLAY & INPUT PIPELINE"),
						Title:        kit.Lit("One Wire Protocol, Two Native Compositors"),
						Lead:         kit.Lit("Compare how the exact same machine-code emit sequence (wl_init -> wl_present_frame -> wl_recv_dispatch) reaches Hyprland's DRM/KMS scanout on Linux versus Windows 11's Desktop Window Manager (DWM)."),
						HeadingLevel: 2,
					})
				},
				func(_ context.Context) h.Node { return windowingArchSVG() },
				func(_ context.Context) h.Node { return tebTrampolineSVG() },
			},
		}),
	)
}

func windowingTableSection(ctx context.Context, rows *rx.Signal[[]WindowHookRow]) h.Node {
	return h.Section(
		sectionPadStyle.Sheet(),
		widgets.Stack(ctx, widgets.StackOpts{
			Gap: widgets.GapLG,
			Items: []func(context.Context) h.Node{
				func(ctx context.Context) h.Node {
					return widgets.PageHeader(ctx, widgets.PageHeaderOpts{
						Eyebrow:      kit.Lit("02 · HOOK-BY-HOOK COMPARISON LEDGER"),
						Title:        kit.Lit("Every Window, Buffer, VSync, DPI & Input Hook Compared (14 Subsystems)"),
						Lead:         kit.Lit("Filter by domain (Transport, ABI & Syscall, Window Lifecycle, Buffers & Present, VSync & Pacing, DPI & Resize, Keyboard & Mouse) or search any syscall/Win32 API (e.g., SCM_RIGHTS, DwmFlush, StretchDIBits, WM_INPUT, ClipCursor, x18)."),
						HeadingLevel: 2,
					})
				},
				func(ctx context.Context) h.Node {
					return widgets.DataTable(ctx, widgets.DataTableOpts[WindowHookRow]{
						Title:      kit.Lit("Hyprland Wayland vs Windows 11 Win32 Windowing Hooks"),
						Rows:       rows,
						Key:        func(r WindowHookRow) string { return r.ID },
						Searchable: true,
						Striped:    true,
						Columns: []widgets.Column[WindowHookRow]{
							{ID: "dom", Title: kit.Lit("Domain"), Sortable: true, Facet: true, Value: func(r WindowHookRow) string { return r.Domain }},
							{ID: "hook", Title: kit.Lit("Windowing Hook"), RowHeader: true, Sortable: true, Value: func(r WindowHookRow) string { return r.Hook }},
							{ID: "hyp", Title: kit.Lit("Hyprland (Linux Wayland)"), Value: func(r WindowHookRow) string { return r.Hyprland }},
							{ID: "win", Title: kit.Lit("Windows 11 ARM64 (Win32 + DWM)"), Value: func(r WindowHookRow) string { return r.Windows }},
							{
								ID:       "mech",
								Title:    kit.Lit("Bridge Strategy"),
								Sortable: true,
								Facet:    true,
								Value:    func(r WindowHookRow) string { return r.Mechanism },
								Cell: func(ctx context.Context, r WindowHookRow) h.Node {
									tone := widgets.ToneInfo
									switch r.Mechanism {
									case "ZERO-COPY BRIDGE", "DIRECT BLIT", "DWM VSYNC", "RAW INPUT":
										tone = widgets.ToneSuccess
									case "TEB TRAMPOLINE", "PER-MONITOR V2":
										tone = widgets.ToneWarning
									}
									return widgets.Badge(ctx, widgets.BadgeOpts{Label: kit.Lit(r.Mechanism), Tone: tone})
								},
							},
							{ID: "note", Title: kit.Lit("Engineering Detail"), Value: func(r WindowHookRow) string { return r.Note }},
						},
					})
				},
			},
		}),
	)
}

func windowingCodeSection(ctx context.Context, tabSig *rx.Signal[string]) h.Node {
	hyprCode := strings.Join([]string{
		"# scripts/emit_m1_hex.py — wl_present_frame (runs identically on Linux & Win64!)",
		"# 1) wl_surface.attach(id=12, op=1, len=20, buf_id=9..11, dx=0, dy=0)",
		"b.movz(0, 12, w=True); b.str_u(0, 10, 0, w=True)",
		"b.mov_imm32(0, (20 << 16) | 1); b.str_u(0, 10, 4, w=True)",
		"# 2) wl_surface.damage_buffer(id=12, op=9, len=24, 0, 0, W, H)",
		"b.movz(0, 12, w=True); b.str_u(0, 10, 20, w=True)",
		"b.mov_imm32(0, (24 << 16) | 9); b.str_u(0, 10, 24, w=True)",
		"# 3) Optional wl_surface.frame(id=12, op=3, len=12, new_id=cb_id) for VSync",
		"st_ldr(0, ST_VSYNC_ON, w=True); b.cbz(0, 'wpf_commit')",
		"b.mov_imm32(1, (12 << 16) | 3); b.str_u(1, 11, 4, w=True)",
		"# 4) wl_surface.commit(id=12, op=6, len=8) -> ONE batched sendto(nr=206)!",
		"b.mov_imm32(0, (8 << 16) | 6); b.str_u(0, 11, 4, w=True)",
		"b.mov(0, 21); b.mov(1, 10); b.movz(8, 206); b.svc(0)",
	}, "\n")

	winCode := strings.Join([]string{
		"// win32/neon3d_win32.c — Intercepting wl_surface.commit & presenting to Win32 HWND",
		"if (obj == 12 && op == 6) { // wl_surface.commit",
		"    if (!g_hwnd) {",
		"        win32_ensure_window(); // Per-Monitor V2 DPI + RegisterRawInputDevices",
		"        queue_xdg_configure((uint32_t)g_win_w, (uint32_t)g_win_h);",
		"    }",
		"    if (g_pending_buf_id) {",
		"        win32_present_buffer(g_pending_buf_id);",
		"        g_pending_buf_id = 0;",
		"    }",
		"}",
		"",
		"// Zero-swizzle XRGB8888 -> top-down 32bpp BI_RGB DIB edge-to-edge present",
		"BITMAPINFO bmi = {0};",
		"bmi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);",
		"bmi.bmiHeader.biWidth = (LONG)bd->w;",
		"bmi.bmiHeader.biHeight = -(LONG)bd->h; // negative = top-down == Wayland XRGB8888",
		"bmi.bmiHeader.biPlanes = 1; bmi.bmiHeader.biBitCount = 32; bmi.bmiHeader.biCompression = BI_RGB;",
		"StretchDIBits(hdc, 0, 0, dst_w, dst_h, 0, 0, bd->w, bd->h, g_shm_base + bd->offset, &bmi, DIB_RGB_COLORS, SRCCOPY);",
	}, "\n")

	trampCode := strings.Join([]string{
		"// win32/syscall_tramp.S — Lockless Windows ARM64 x18 TEB restoration",
		"sub  sp, sp, #0x320               // Allocate 800-byte Win32RegFrame",
		"// ... save x0..x30, q0..q31, and FPCR ...",
		"adrp x9, g_wpool_base",
		"ldr  x9, [x9, :lo12:g_wpool_base]",
		"sub  x11, sp, x9                  // Offset inside 32 x 64 KiB worker stack pool",
		"cmp  x11, #0x200000",
		"b.hs 1f                           // Main thread -> tid = 0",
		"lsr  x11, x11, #16                // Worker thread -> tid = 1..19",
		"b    2f",
		"1: mov x11, #0",
		"2: adrp x9, g_teb_table",
		"add  x9, x9, :lo12:g_teb_table",
		"ldr  x18, [x9, x11, lsl #3]       // Restore genuine Windows NtCurrentTeb()!",
		"mov  x0, sp; mov x29, sp; bl win32_syscall_dispatch",
	}, "\n")

	return h.Section(
		sectionPadStyle.Sheet(),
		widgets.Stack(ctx, widgets.StackOpts{
			Gap: widgets.GapLG,
			Items: []func(context.Context) h.Node{
				func(ctx context.Context) h.Node {
					return widgets.PageHeader(ctx, widgets.PageHeaderOpts{
						Eyebrow:      kit.Lit("03 · REAL CODE FROM THE REPOSITORY"),
						Title:        kit.Lit("Inspect the Actual Wire Emitter, Win32 Translator & x18 Trampoline"),
						Lead:         kit.Lit("Switch tabs to see the exact machine-code emitter sequence for Hyprland, the C Win32/DWM translator, and the AArch64 assembly trampoline that keeps Windows ARM64 happy."),
						HeadingLevel: 2,
					})
				},
				func(ctx context.Context) h.Node {
					return widgets.Tabs(ctx, widgets.TabsOpts{
						Label: kit.Lit("Windowing Implementation Code"),
						Value: tabSig,
						Tabs: []widgets.Tab{
							{
								ID:    "hyprland",
								Label: kit.Lit("Hyprland Wire Present"),
								Badge: kit.Lit("emit_m1_hex.py"),
								Body: func(ctx context.Context) h.Node {
									return widgets.CodeBlock(ctx, widgets.CodeBlockOpts{
										Title:       kit.Lit("scripts/emit_m1_hex.py — Batched Wayland Present (1 sendto syscall)"),
										Language:    "python",
										Code:        hyprCode,
										LineNumbers: true,
									})
								},
							},
							{
								ID:    "win32",
								Label: kit.Lit("Win32 Commit & DIB Present"),
								Badge: kit.Lit("neon3d_win32.c"),
								Body: func(ctx context.Context) h.Node {
									return widgets.CodeBlock(ctx, widgets.CodeBlockOpts{
										Title:       kit.Lit("win32/neon3d_win32.c — Wayland Wire Intercept -> StretchDIBits(XRGB8888)"),
										Language:    "c",
										Code:        winCode,
										LineNumbers: true,
									})
								},
							},
							{
								ID:    "tramp",
								Label: kit.Lit("ARM64 x18 TEB Trampoline"),
								Badge: kit.Lit("syscall_tramp.S"),
								Body: func(ctx context.Context) h.Node {
									return widgets.CodeBlock(ctx, widgets.CodeBlockOpts{
										Title:       kit.Lit("win32/syscall_tramp.S — Full Register Preservation & TEB Recovery"),
										Language:    "asm",
										Code:        trampCode,
										LineNumbers: true,
									})
								},
							},
						},
					})
				},
			},
		}),
	)
}

func windowingWarStoriesSection(ctx context.Context) h.Node {
	return h.Section(
		sectionPadStyle.Sheet(),
		widgets.Stack(ctx, widgets.StackOpts{
			Gap: widgets.GapLG,
			Items: []func(context.Context) h.Node{
				func(ctx context.Context) h.Node {
					return widgets.PageHeader(ctx, widgets.PageHeaderOpts{
						Eyebrow:      kit.Lit("04 · REAL CROSS-OS ENGINEERING PITFALLS WE SOLVED"),
						Title:        kit.Lit("Three Subtle Traps When Bridging Hyprland Hooks to Windows 11"),
						Lead:         kit.Lit("Getting bare-metal AArch64 rendering to fill a live Windows 11 window at 319 FPS without tearing, clipping, or crashing exposed three OS-level subtleties."),
						HeadingLevel: 2,
					})
				},
				func(ctx context.Context) h.Node {
					return widgets.FeatureGrid(ctx, widgets.FeatureGridOpts{
						Label:   kit.Lit("Cross-OS windowing traps"),
						Columns: 3,
						Ruled:   true,
						Items: []widgets.CardOpts{
							{
								Eyebrow: kit.Lit("TRAP 01 · MIXED-DPI SURFACE CLIPPING"),
								Title:   kit.Lit("150%/175% Scaling Left Black Borders"),
								Tone:    widgets.ToneDanger,
								Text:    kit.Lit("Without DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 (-4) + AdjustWindowRectExForDpi + WM_DPICHANGED, Windows bitmap-scaled the window so StretchDIBits didn't match the physical client rect. Enabling Per-Monitor V2 + stretching to GetClientRect() fixed edge-to-edge rendering across mixed-DPI monitors."),
							},
							{
								Eyebrow: kit.Lit("TRAP 02 · ARM64 x18 TEB CLOBBER"),
								Title:   kit.Lit("Win32 APIs Crash if x18 != TEB"),
								Tone:    widgets.ToneWarning,
								Text:    kit.Lit("Linux ELF64 code treats x18 as a free temporary register, whereas Windows ARM64 stores NtCurrentTeb() in x18. Calling CreateWindowExA, StretchDIBits, or WaitOnAddress with an engine scratch value in x18 faults immediately inside ntdll.dll — solved by lockless SP-to-TID TEB recovery in syscall_tramp.S."),
							},
							{
								Eyebrow: kit.Lit("TRAP 03 · WIN32 MESSAGE PUMP STARVATION"),
								Title:   kit.Lit("Blocking recvfrom Freezes HWND"),
								Tone:    widgets.ToneInfo,
								Text:    kit.Lit("On Hyprland, blocking on recvfrom(wl_sock) waits peacefully for wl_callback.done. On Windows, any thread owning an HWND MUST pump PeekMessageA/DispatchMessageA continuously or DWM marks the window 'Not Responding'. Pumping both before and after DwmFlush() keeps input latency sub-millisecond."),
							},
						},
					})
				},
				func(ctx context.Context) h.Node {
					return widgets.Accordion(ctx, widgets.AccordionOpts{
						Multiple: true,
						Open:     []int{0},
						Sections: []widgets.Section{
							{
								ID:    "win-why-wire",
								Title: kit.Lit("Why Translate Wayland Wire Packets Instead of Writing a Second Engine Display Backend?"),
								Badge: kit.Lit("0 Engine Branches"),
								Body: func(_ context.Context) h.Node {
									return h.P(h.T("Because Wayland's binary wire format is extraordinarily compact (an 8-byte header [u32 obj_id, u16 size, u16 opcode] followed by 32-bit aligned args), parsing the 6 opcodes NEON-3D emits takes < 75 lines of C in win32/neon3d_win32.c. That meant ZERO Windows-specific windowing branches inside the 98 KiB AArch64 engine core, 100% shared triple-buffer/resize/FPS-camera logic across Linux and Windows, and a clean seam if we ever swap StretchDIBits for a DirectComposition or Vulkan WSI present path."))
								},
							},
							{
								ID:    "win-perf",
								Title: kit.Lit("Presentation Overhead: Hyprland Zero-Copy memfd vs Win32 StretchDIBits"),
								Badge: kit.Lit("Zero Pixel Swizzle"),
								Body: func(_ context.Context) h.Node {
									return h.P(h.T("On Hyprland, wl_surface.commit sends 64 bytes over AF_UNIX and hands the compositor direct page-table access to our memfd_create buffer — zero CPU copies. On Windows 11, StretchDIBits(BI_RGB 32bpp, biHeight=-h) performs one fast L3/DRAM copy from g_shm_base into the GDI/DWM surface with zero color conversion (because top-down 32bpp BI_RGB is byte-identical to Wayland XRGB8888), keeping 720p live playback pinned to monitor refresh with negligible CPU cost and leaving --bench completely free of display overhead."))
								},
							},
						},
					})
				},
			},
		}),
	)
}
