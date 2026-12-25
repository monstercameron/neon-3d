package ui

import (
	"context"
	"fmt"
	"slices"
	"strings"

	"github.com/monstercameron/GoWebFrameWerks/h"
	"github.com/monstercameron/GoWebFrameWerks/router"
	"github.com/monstercameron/GoWebFrameWerks/rx"
	"github.com/monstercameron/GoWebFrameWidgets/charts"
	"github.com/monstercameron/GoWebFrameWidgets/kit"
	"github.com/monstercameron/GoWebFrameWidgets/widgets"
)

// Dedicated page explaining vercel-labs/zerolang, why it inspired NEON-3D,
// and exactly how its .hex format, static verifiers, and proof receipts were used.

type ZeroHelloRow struct {
	ID      string
	Binary  string
	Build   string
	Bytes   string
	Ratio   string
	P50Us   string
	Verdict string
}

var zeroHelloRows = []ZeroHelloRow{
	{
		ID:      "zero",
		Binary:  "hello_zero (hello.hex)",
		Build:   "zero pack --file hello.hex --executable",
		Bytes:   "222 B",
		Ratio:   "1.0x",
		P50Us:   "123.6 us",
		Verdict: "Kernel execve floor; 0 compiler/linker/libc",
	},
	{
		ID:      "nostdlib",
		Binary:  "hello_c_nostdlib",
		Build:   "gcc -Os -nostdlib -static -s -Wl,-n",
		Bytes:   "848 B",
		Ratio:   "3.8x",
		P50Us:   "117.0 us",
		Verdict: "Same syscall speed; still carries 7 ELF sections",
	},
	{
		ID:      "dyn",
		Binary:  "hello_c_default",
		Build:   "gcc -O2 (dynamic glibc)",
		Bytes:   "70,672 B",
		Ratio:   "318.3x",
		P50Us:   "330.9 us",
		Verdict: "2.7x slower spawn (ld-linux + libc.so init)",
	},
	{
		ID:      "static",
		Binary:  "hello_c_static",
		Build:   "gcc -O2 -static -s (static glibc)",
		Bytes:   "603,552 B",
		Ratio:   "2,718.7x",
		P50Us:   "231.5 us",
		Verdict: "2,719x larger binary; __libc_start_main tax",
	},
}

var zeroPopcountLabels = kit.Lits(
	"popcount_neon.hex (312 B)",
	"GCC -O3 <arm_neon.h> (352 B)",
	"GCC -O2 Scalar SWAR (136 B)",
	"GCC -O3 __builtin_popcountll",
)

var zeroPopcountValues = []charts.Values{
	{
		Key:    "gbs",
		Name:   kit.Lit("16 MiB Streaming Peak (GB/s on Qualcomm Oryon)"),
		Slot:   1,
		Values: []float64{112.91, 112.59, 34.18, 23.62},
	},
}

type ZeroProofRow struct {
	ID       string
	Kernel   string
	Bytes    string
	Insns    string
	Profile  string
	VCs      string
	Receipt  string
	Honest   string
}

var zeroProofRows = []ZeroProofRow{
	{
		ID:      "bbox",
		Kernel:  "proofs/bbox_clamp_u64",
		Bytes:   "20 B",
		Insns:   "5",
		Profile: "zerolang-leaf-arm64-v1",
		VCs:     "vc_non_vacuity + vc_entry_0_ret (.smt2)",
		Receipt: "EMITTED (ok: true)",
		Honest:  "solver: none in shipped receipt; checked by verify-leaf + oracle",
	},
	{
		ID:      "edge",
		Kernel:  "proofs/edge_eval_28_4",
		Bytes:   "12 B",
		Insns:   "3",
		Profile: "zerolang-leaf-arm64-v1",
		VCs:     "vc_non_vacuity + vc_entry_0_ret (.smt2)",
		Receipt: "EMITTED (ok: true)",
		Honest:  "solver: none in shipped receipt; 28.4 fixed-point edge eval",
	},
	{
		ID:      "morton",
		Kernel:  "proofs/morton4x4_encode",
		Bytes:   "32 B",
		Insns:   "8",
		Profile: "zerolang-leaf-arm64-v1",
		VCs:     "vc_non_vacuity + vc_entry_0_ret (.smt2)",
		Receipt: "EMITTED (ok: true)",
		Honest:  "solver: none in shipped receipt; 4x4 Morton Z-order swizzle",
	},
}

var zeroWorkflowSteps = []widgets.FlowStep{
	{Kind: widgets.FlowStart, Label: kit.Lit("1. Author in .hex"), Detail: kit.Lit("Started by hand-writing annotated AArch64 hex files (hello.hex 222 B, popcount_neon.hex 312 B, neon3d_m0_smoke.hex 614 B) in zerolang's offset-ruler format.")},
	{Kind: widgets.FlowAction, Label: kit.Lit("2. Scale via Meta-Emitter"), Detail: kit.Lit("As the engine grew past a few kilobytes, Python instruction encoders (scripts/emit_*.py) took over emitting the exact same annotated .hex byte stream for both Oryon and N1X.")},
	{Kind: widgets.FlowCondition, Label: kit.Lit("3. zero lint-offsets"), Detail: kit.Lit("Fail-closed static check over every byte offset ruler and branch encoding across 54,000+ instructions (zero gaps, zero undefined AArch64 opcodes).")},
	{Kind: widgets.FlowAction, Label: kit.Lit("4. zero pack & Direct PE/ELF"), Detail: kit.Lit("Packs verified .hex bytes straight into W^X static PIE ELF64 (Linux) and pure-.hex PE32+ (Windows 11 ARM64) with zero C compiler, zero assembler, and zero linker.")},
	{Kind: widgets.FlowAction, Label: kit.Lit("5. verify-leaf & zero prove"), Detail: kit.Lit("Statically checks pure leaf kernels for stack safety, ABI callee-saved rules, and in-bounds loads; emits SMT-LIB2 verification conditions under proofs/.")},
	{Kind: widgets.FlowEnd, Label: kit.Lit("6. Embed a 1.1 KiB Lua JIT"), Detail: kit.Lit("Gameplay and scripting stay readable in scripts/range_game.lua, compiled inside the binary into 24-register zero-spill AArch64 machine code (30.7x faster than the VM).")},
}

func zerolangPage(ctx context.Context, rc *router.Context) h.Node {
	helloSig := rx.NewEqual(zeroHelloRows, slices.Equal[[]ZeroHelloRow])
	proofSig := rx.NewEqual(zeroProofRows, slices.Equal[[]ZeroProofRow])

	body := widgets.Container(ctx, widgets.ContainerOpts{
		Tag: "main",
		Fit: widgets.FitWide,
		Body: func(ctx context.Context) h.Node {
			return widgets.Stack(ctx, widgets.StackOpts{
				Gap: widgets.GapNone,
				Items: []func(context.Context) h.Node{
					zerolangHeaderSection,
					zerolangStatStrip,
					zerolangInspirationSection,
					zerolangDiagramSection,
					zerolangWorkflowSection,
					func(ctx context.Context) h.Node {
						return zerolangDayOneSection(ctx, helloSig)
					},
					func(ctx context.Context) h.Node {
						return zerolangProofsSection(ctx, proofSig)
					},
					zerolangSmokeCodeSection,
					zerolangTakeawaysSection,
				},
			})
		},
	})
	return pageShell(ctx, rc, "zerolang", "zerolang · The Inspiration & Machine-Code Toolchain Behind NEON-3D", body)
}

func zerolangHeaderSection(ctx context.Context) h.Node {
	return h.Section(
		pageTopStyle.Sheet(),
		widgets.PageHeader(ctx, widgets.PageHeaderOpts{
			Eyebrow:      kit.Lit("The spark behind NEON-3D · vercel-labs/zerolang"),
			Title:        kit.Lit("zerolang: The Inspiration That Started This Entire Engine"),
			Lead:         kit.Lit("NEON-3D exists because of vercel-labs/zerolang — an open-source toolchain for agent-written machine code with no source language, no compiler, no assembler, and no linker. Seeing zerolang pack and verify raw AArch64 hex bytes inspired one radical question: how far can we push direct-to-silicon emission before we actually miss a programming language?"),
			HeadingLevel: 1,
			Actions: []widgets.Action{
				{ID: "zero-repo", Label: kit.Lit("vercel-labs/zerolang ↗"), Href: "https://github.com/vercel-labs/zerolang", Variant: kit.Primary},
				{ID: "zero-prove", Label: kit.Lit("zero prove docs ↗"), Href: "https://github.com/vercel-labs/zerolang/blob/main/docs/experimental/prove.md", Variant: kit.Outline},
				{ID: "zero-home", Label: kit.Lit("Back to Thesis & Video"), Href: "/", Variant: kit.Outline},
			},
		}),
		tileField(7),
	)
}

func zerolangStatStrip(ctx context.Context) h.Node {
	return statStrip(ctx, "From 222-byte hello.hex to a full 3D engine", []widgets.StatItem{
		{Kind: kit.Lit("Day 1"), Label: kit.Lit("hello.hex Static ELF64"), Value: kit.Lit("222"), Unit: kit.Lit("bytes"), Note: kit.Lit("318x smaller than gcc -O2 · 2,719x smaller than static glibc")},
		{Kind: kit.Lit("Milestone 0"), Label: kit.Lit("neon3d_m0_smoke.hex"), Value: kit.Lit("614"), Unit: kit.Lit("bytes"), Note: kit.Lit("Live 512-bit SME FMOPA + hardware CRC32C, zero libc")},
		{Kind: kit.Lit("Full Engine"), Label: kit.Lit("Linux ELF64 / Win64 PE32+"), Value: kit.Lit("210.9 / 231.5"), Unit: kit.Lit("KiB"), Note: kit.Lit("Rebuilds byte for byte from source, zero C/LLVM/linker")},
		{Kind: kit.Lit("Leaf VCs"), Label: kit.Lit("zero prove Receipts"), Value: kit.Lit("3"), Unit: kit.Lit("kernels"), Note: kit.Lit("SMT-LIB2 VCs emitted under proofs/ (receipts: solver: none)")},
	})
}

func zerolangInspirationSection(ctx context.Context) h.Node {
	return h.Section(
		h.ID("inspiration"),
		sectionPadStyle.Sheet(),
		widgets.Stack(ctx, widgets.StackOpts{
			Gap: widgets.GapLG,
			Items: []func(context.Context) h.Node{
				func(ctx context.Context) h.Node {
					return widgets.PageHeader(ctx, widgets.PageHeaderOpts{
						Title:        kit.Lit("What zerolang Is — And Why It Lit the Fuse"),
						Lead:         kit.Lit("Programming languages were invented for human fingers and human eyes. AI agents do not need syntactic sugar to emit valid bitfields — they need fast, fail-closed verification."),
						HeadingLevel: 2,
					})
				},
				func(ctx context.Context) h.Node {
					return h.Div(
						journeyProseStyle.Sheet(),
						h.P(proseStyle.Sheet(), h.T("Created by Vercel Labs (Apache-2.0), zerolang treats raw x86-64, AArch64, and WebAssembly machine-code bytes as the primary source artifact. Instead of compiling text through a 20-layer compiler, assembler, and linker pipeline, you author annotated hex listings with explicit byte-offset rulers and hand them to a strict verifier: zero lint-offsets checks byte alignment and offsets, zero pack turns the listing straight into a W^X executable, zero verify-leaf statically proves bounds and register-ABI safety for leaf routines, and experimental zero prove emits SMT-LIB2 verification conditions for functional correctness.")),
						h.P(proseStyle.Sheet(), h.T("On December 22, 2026, we installed zero 0.16.0 on an 18-core Qualcomm Oryon AArch64 laptop and ran two baseline tests: a 222-byte static PIE ELF64 Hello World and a 312-byte 4x-unrolled NEON popcount kernel. The popcount kernel passed zero verify-leaf on the first day and tied GCC -O3 <arm_neon.h> at 112.9 GB/s while shrinking code size by 40 bytes. That single result sparked NEON-3D: could we keep pushing zerolang's direct-to-machine-code philosophy all the way to a playable, Triple-A-featured 3D engine — with PBR, TAA, GTAO, Bloom, Jolt physics, skeletal skinning, live neural cloth, 16-voice audio, and dual-OS windowing — without ever invoking a C compiler or linker?")),
					)
				},
			},
		}),
	)
}

func zerolangArchSVG() h.Node {
	return frame(
		"Comparison between a traditional 20-layer compiler stack and NEON-3D's zerolang-inspired direct machine-code pipeline",
		h.Svg(
			svgFullStyle.Sheet(),
			h.Attr("viewBox", "0 0 1160 360"),
			h.Attr("role", "img"),
			h.Attr("aria-label", "Traditional compiler stack versus NEON-3D zerolang direct machine-code stack"),

			svgMono(18, 24, "TRADITIONAL 20-LAYER COMPILER STACK VS NEON-3D'S ZEROLANG-INSPIRED TWO-TIER ARCHITECTURE", "var(--fw-muted)", 11, "start"),

			// Top track: Traditional compiler stack
			svgBox(18, 42, 1124, 92, "var(--fw-surface-elev)", "var(--fw-border-strong)", 8),
			svgTxt(34, 66, "Traditional Software Stack (C / C++ / Rust + LLVM + OS Libraries)", "var(--fw-muted)", 13, svgBold, "start"),
			svgBox(34, 80, 145, 38, "var(--fw-surface)", "var(--fw-border)", 6),
			svgMono(106, 103, "High-Level Source", "var(--fw-fg)", 11, "middle"),
			svgArrow(179, 99, 203, 99, "var(--fw-border-strong)"),
			svgBox(203, 80, 155, 38, "var(--fw-surface)", "var(--fw-border)", 6),
			svgMono(280, 103, "AST + Middle IR", "var(--fw-fg)", 11, "middle"),
			svgArrow(358, 99, 382, 99, "var(--fw-border-strong)"),
			svgBox(382, 80, 175, 38, "var(--fw-surface)", "var(--fw-border)", 6),
			svgMono(469, 103, "LLVM + RegAlloc", "var(--fw-fg)", 11, "middle"),
			svgArrow(557, 99, 581, 99, "var(--fw-border-strong)"),
			svgBox(581, 80, 165, 38, "var(--fw-surface)", "var(--fw-border)", 6),
			svgMono(663, 103, "Assembler + Linker", "var(--fw-fg)", 11, "middle"),
			svgArrow(746, 99, 770, 99, "var(--fw-border-strong)"),
			svgBox(770, 80, 170, 38, "var(--fw-surface)", "var(--fw-border)", 6),
			svgMono(855, 103, "libc / CRT / SDL", "var(--fw-fg)", 11, "middle"),
			svgArrow(940, 99, 964, 99, "var(--fw-border-strong)"),
			svgBox(964, 80, 162, 38, "var(--n3d-fill-rose)", "var(--fw-rose)", 6),
			svgMono(1045, 103, "Multi-MB Binary", "var(--fw-rose)", 11, "middle"),

			// Bottom track: NEON-3D + zerolang two-tier model
			svgBox(18, 156, 1124, 186, "var(--fw-surface-elev)", "var(--n3d-mem-cache)", 8),
			svgTxt(34, 182, "NEON-3D Two-Tier Stack (Inspired by vercel-labs/zerolang)", "var(--fw-fg)", 14, svgBold, "start"),
			svgMono(1126, 182, "0 C COMPILER · 0 ASSEMBLER · 0 LINKER · 0 LIBC · 0 CRT", "var(--n3d-mem-cache)", 10, "end"),

			// Tier 1 boxes
			svgBox(34, 200, 210, 62, "var(--n3d-fill-amber)", "var(--n3d-mem-cache)", 6),
			svgTxt(139, 224, "Deterministic Meta-Emitter", "var(--fw-fg)", 12, svgBold, "middle"),
			svgMono(139, 245, "scripts/emit_*.py (Oryon + N1X)", "var(--fw-muted)", 10, "middle"),

			svgArrow(244, 231, 274, 231, "var(--n3d-mem-cache)"),

			svgBox(274, 200, 220, 62, "var(--n3d-fill-blue)", "var(--fw-blue)", 6),
			svgTxt(384, 224, "zerolang .hex Byte Stream", "var(--fw-fg)", 12, svgBold, "middle"),
			svgMono(384, 245, "src/aarch64/*.hex (54k+ insns)", "var(--fw-muted)", 10, "middle"),

			svgArrow(494, 231, 524, 231, "var(--fw-blue)"),

			svgBox(524, 200, 250, 62, "var(--n3d-fill-emerald)", "var(--fw-emerald)", 6),
			svgTxt(649, 224, "Fail-Closed Verification", "var(--fw-fg)", 12, svgBold, "middle"),
			svgMono(649, 245, "lint-offsets · verify-leaf · zero prove", "var(--fw-muted)", 10, "middle"),

			svgArrow(774, 231, 804, 231, "var(--fw-emerald)"),

			svgBox(804, 200, 322, 62, "var(--n3d-fill-violet)", "var(--fw-chart-5)", 6),
			svgTxt(965, 224, "Standalone Bare-Metal Executables", "var(--fw-fg)", 12, svgBold, "middle"),
			svgMono(965, 245, "215.9 KiB Linux ELF64 · 231.5 KiB Win64 PE", "var(--fw-muted)", 10, "middle"),

			// Tier 2 bar underneath
			svgBox(34, 278, 1092, 46, "var(--fw-surface)", "var(--fw-blue)", 6),
			svgTxt(50, 305, "Tier 2 · Embedded Self-Hosted Lua JIT (1.1 KiB inside binary):", "var(--fw-blue)", 12, svgBold, "start"),
			svgMono(485, 305, "scripts/range_game.lua -> 24-reg zero-spill AArch64 (s8..s31) -> 30.7x faster gameplay scripting", "var(--fw-fg)", 11, "start"),
		),
	)
}

func zerolangDiagramSection(ctx context.Context) h.Node {
	return h.Section(
		h.ID("stack"),
		sectionPadStyle.Sheet(),
		widgets.Stack(ctx, widgets.StackOpts{
			Gap: widgets.GapLG,
			Items: []func(context.Context) h.Node{
				func(ctx context.Context) h.Node {
					return widgets.PageHeader(ctx, widgets.PageHeaderOpts{
						Title:        kit.Lit("How We Adapted zerolang's Architecture for a Full 3D Engine"),
						Lead:         kit.Lit("Hand-typing raw hex works up to a few hundred instructions. To scale to 54,000+ instructions across two different ARM64 chips and two operating systems, we kept zerolang's exact .hex format and static checks — and drove them from a parameterized Python meta-emitter plus an embedded Lua JIT."),
						HeadingLevel: 2,
					})
				},
				func(_ context.Context) h.Node {
					return zerolangArchSVG()
				},
			},
		}),
	)
}

func zerolangWorkflowSection(ctx context.Context) h.Node {
	return h.Section(
		h.ID("workflow"),
		sectionPadStyle.Sheet(),
		widgets.Stack(ctx, widgets.StackOpts{
			Gap: widgets.GapLG,
			Items: []func(context.Context) h.Node{
				func(ctx context.Context) h.Node {
					return widgets.PageHeader(ctx, widgets.PageHeaderOpts{
						Title:        kit.Lit("Six Steps From Annotated Hex to Live Pixels"),
						Lead:         kit.Lit("Every binary in this repository passes through the exact same deterministic byte-emission and verification flow."),
						HeadingLevel: 2,
					})
				},
				func(ctx context.Context) h.Node {
					return widgets.FlowSteps(ctx, widgets.FlowStepsOpts{
						Label: kit.Lit("How NEON-3D uses zerolang from hex listing to running engine"),
						Steps: zeroWorkflowSteps,
					})
				},
			},
		}),
	)
}

func zerolangDayOneSection(ctx context.Context, helloSig *rx.Signal[[]ZeroHelloRow]) h.Node {
	return h.Section(
		h.ID("day-one"),
		sectionPadStyle.Sheet(),
		widgets.Stack(ctx, widgets.StackOpts{
			Gap: widgets.GapLG,
			Items: []func(context.Context) h.Node{
				func(ctx context.Context) h.Node {
					return widgets.PageHeader(ctx, widgets.PageHeaderOpts{
						Title:        kit.Lit("Day-1 Proof Points: hello.hex (222 B) & popcount_neon.hex (112.9 GB/s)"),
						Lead:         kit.Lit("Before writing a single triangle, we benchmarked raw zerolang AArch64 hex straight against GCC on Qualcomm Oryon (3,000 interleaved runs for hello; 16 MiB streaming for popcount). Those two experiments proved the thesis worth chasing."),
						HeadingLevel: 2,
					})
				},
				func(ctx context.Context) h.Node {
					return charts.Bar(ctx, charts.BarOpts{
						Title:       kit.Lit("Experiment 2: 16 MiB NEON Popcount Throughput (GB/s on Qualcomm Oryon)"),
						Labels:      func(*rx.Track) []kit.Text { return zeroPopcountLabels },
						Series:      func(*rx.Track) []charts.Values { return zeroPopcountValues },
						Horizontal:  true,
						ShowValues:  true,
						DataToggle:  true,
						Legend:      charts.LegendNone,
						ValueTitle:  kit.Lit("Peak Throughput (GB/s)"),
						FormatValue: func(v float64) string { return fmt.Sprintf("%.2f GB/s", v) },
					})
				},
				func(ctx context.Context) h.Node {
					return widgets.DataTable(ctx, widgets.DataTableOpts[ZeroHelloRow]{
						Title:   kit.Lit("Experiment 1: Static PIE ELF64 hello.hex vs GCC Builds (3,000 Interleaved Runs)"),
						Rows:    helloSig,
						Key:     func(r ZeroHelloRow) string { return r.ID },
						Striped: true,
						Columns: []widgets.Column[ZeroHelloRow]{
							{ID: "bin", Title: kit.Lit("Binary"), RowHeader: true, Value: func(r ZeroHelloRow) string { return r.Binary }},
							{ID: "build", Title: kit.Lit("Build Command"), Value: func(r ZeroHelloRow) string { return r.Build }},
							{ID: "bytes", Title: kit.Lit("Size"), Value: func(r ZeroHelloRow) string { return r.Bytes }},
							{ID: "ratio", Title: kit.Lit("vs zerolang"), Value: func(r ZeroHelloRow) string { return r.Ratio }},
							{ID: "p50", Title: kit.Lit("p50 Spawn"), Value: func(r ZeroHelloRow) string { return r.P50Us }},
							{ID: "verdict", Title: kit.Lit("Finding"), Value: func(r ZeroHelloRow) string { return r.Verdict }},
						},
					})
				},
			},
		}),
	)
}

func zerolangProofsSection(ctx context.Context, proofSig *rx.Signal[[]ZeroProofRow]) h.Node {
	return h.Section(
		h.ID("proofs"),
		sectionPadStyle.Sheet(),
		widgets.Stack(ctx, widgets.StackOpts{
			Gap: widgets.GapLG,
			Items: []func(context.Context) h.Node{
				func(ctx context.Context) h.Node {
					return widgets.PageHeader(ctx, widgets.PageHeaderOpts{
						Title:        kit.Lit("zero prove Leaf Kernels — And an Honest Accounting of What Is Checked"),
						Lead:         kit.Lit("zerolang ships an experimental zero prove subcommand that lowers pure leaf functions to SMT-LIB2 bit-vector verification conditions. We emitted VCs for three core rasterizer math leaves in proofs/ — and we report their exact receipt status honestly."),
						HeadingLevel: 2,
					})
				},
				func(ctx context.Context) h.Node {
					return widgets.DataTable(ctx, widgets.DataTableOpts[ZeroProofRow]{
						Title:   kit.Lit("Shipped zerolang-proof-receipt-v2 Artifacts in proofs/"),
						Rows:    proofSig,
						Key:     func(r ZeroProofRow) string { return r.ID },
						Striped: true,
						Columns: []widgets.Column[ZeroProofRow]{
							{ID: "kernel", Title: kit.Lit("Proof Directory"), RowHeader: true, Value: func(r ZeroProofRow) string { return r.Kernel }},
							{ID: "bytes", Title: kit.Lit("Code"), Value: func(r ZeroProofRow) string { return r.Bytes }},
							{ID: "insns", Title: kit.Lit("Insns"), Value: func(r ZeroProofRow) string { return r.Insns }},
							{ID: "vcs", Title: kit.Lit("Emitted SMT-LIB2 VCs"), Value: func(r ZeroProofRow) string { return r.VCs }},
							{
								ID: "receipt", Title: kit.Lit("Receipt"), Value: func(r ZeroProofRow) string { return r.Receipt },
								Cell: func(ctx context.Context, r ZeroProofRow) h.Node {
									return widgets.Badge(ctx, widgets.BadgeOpts{Label: kit.Lit(r.Receipt), Tone: widgets.ToneInfo})
								},
							},
							{ID: "honest", Title: kit.Lit("Exact Status"), Value: func(r ZeroProofRow) string { return r.Honest }},
						},
					})
				},
				func(ctx context.Context) h.Node {
					return widgets.Callout(ctx, widgets.CalloutOpts{
						Tone:  widgets.ToneWarning,
						Title: kit.Lit("Honest Scope: VCs Emitted, Not Full-Engine Formal Proof"),
						Body:  calloutProse("All three receipts under proofs/ record verdict: EMITTED with solver: none — the SMT-LIB2 bit-vector queries were generated by zero prove, while verification of the shipped 215.9 KiB engine relies on zero lint-offsets, byte-for-byte deterministic rebuilds, encoder-level register-31 SP/XZR assertions, static Windows x18 TEB write scans (0 writes), 145 automated gameplay checks, and bit-exact CRC32C determinism across single- and multi-threaded runs."),
					})
				},
			},
		}),
	)
}

func zerolangSmokeCodeSection(ctx context.Context) h.Node {
	snippet := strings.Join([]string{
		"; neon3d_m0_smoke — Milestone 0 standalone static PIE ELF64 (Linux AArch64, W^X)",
		"; Executes live 512-bit SME 16x16 FMOPA (u x v -> 256 FP32s) + hardware CRC32C.",
		"; Zero libc, zero compiler, zero assembler, zero linker — 614 bytes total (0x0266).",
		"",
		"0000: 7f 45 4c 46 02 01 01 00 00 00 00 00 00 00 00 00  ; ELF64 LSB v1",
		"0010: 03 00 b7 00 01 00 00 00                          ; ET_DYN, EM_AARCH64",
		"0018: b0 00 00 00 00 00 00 00                          ; e_entry = 0x00b0",
		"...",
		"; --- Live 512-bit SME 16x16 FMOPA directly in raw hex ---",
		"00c0: 7f 47 03 d5  ; smstart",
		"00c4: ff 00 08 c0  ; zero {za}",
		"00c8: e0 e3 98 25  ; ptrue p0.s",
		"00cc: 00 a0 40 a5  ; ld1w {z0.s}, p0/z, [x0]",
		"00d0: 21 a0 40 a5  ; ld1w {z1.s}, p0/z, [x1]",
		"00d4: 00 00 81 80  ; fmopa za0.s, p0/m, p0/m, z0.s, z1.s",
		"00f0: 7f 46 03 d5  ; smstop",
	}, "\n")

	return h.Section(
		h.ID("smoke"),
		sectionPadStyle.Sheet(),
		widgets.Stack(ctx, widgets.StackOpts{
			Gap: widgets.GapLG,
			Items: []func(context.Context) h.Node{
				func(ctx context.Context) h.Node {
					return widgets.PageHeader(ctx, widgets.PageHeaderOpts{
						Title:        kit.Lit("Milestone 0: Where the 3D Engine Literally Began"),
						Lead:         kit.Lit("src/aarch64/neon3d_m0_smoke.hex is still checked into the repo — 614 bytes of raw ELF64 headers, 512-bit SME matrix instructions, and hardware CRC32C packed directly with zero pack."),
						HeadingLevel: 2,
					})
				},
				func(ctx context.Context) h.Node {
					return widgets.CodeBlock(ctx, widgets.CodeBlockOpts{
						Title:       kit.Lit("src/aarch64/neon3d_m0_smoke.hex (614 B standalone static PIE ELF64)"),
						Language:    "asm",
						Code:        snippet,
						LineNumbers: true,
					})
				},
			},
		}),
	)
}

func zerolangTakeawaysSection(ctx context.Context) h.Node {
	return h.Section(
		h.ID("verdict"),
		sectionPadStyle.Sheet(),
		widgets.Callout(ctx, widgets.CalloutOpts{
			Tone:  widgets.ToneSuccess,
			Title: kit.Lit("What zerolang Proved — And What It Didn't"),
			Body: calloutClauses("Building NEON-3D on zerolang's thesis taught us three clear engineering lessons: " +
				"(1) Direct emission buys total control and extreme density: a full PBR + physics + neural cloth + audio + Lua JIT engine fits in 215.9 KiB on Linux and 231.5 KiB on Windows with zero external runtime; " +
				"(2) Speed comes from knowing the silicon, not hiding from C: when Clang -O3 C runs the exact same algorithm (win32/bench_c_vs_asm.c), it ties our raw .hex kernel within 3%, while both beat idiomatic portable C by 4.6x–4.7x; " +
				"(3) Verification replaces syntax: once you drop compilers, automated invariants (zero lint-offsets, register-31 assertions, x18 TEB scans, and deterministic CRC32C tests) become non-negotiable. " +
				"Result: zerolang showed that a two-tier stack — a verified bare-metal emitter at the bottom and a tiny embedded JIT at the top — can replace 20 layers of traditional build infrastructure."),
		}),
	)
}
