package ui

import (
	"context"

	"github.com/monstercameron/GoWebFrameWerks/h"
)

// What devlog sections 63 to 65 added to the two microarchitecture pages.

func archRangeSection(ctx context.Context) h.Node {
	return section(ctx, "range", "Inside a First-Person Frame Today",
		"The rebuilt shooting range shades far more per pixel than the scenes above, and much of the frame was rebuilt around that. All of this is the Oryon build in first person; N1X shares only the banner step.",
		plainTable("The range before and after one day of speed work (median of paired bursts, 17 threads, 89 to 95 °C)", []string{"Resolution", "Still camera", "Moving camera"}, [][]string{
			{"1280 x 720", "8.94 to 4.15 ms", "10.09 to 4.43 ms"},
			{"1920 x 1080", "19.57 to 8.97 ms", "22.05 to 9.10 ms"},
			{"3840 x 2160", "73.19 to 32.05 ms", "93.49 to 33.58 ms"},
		}),
		plainTable("What the frame does differently (720p, still / moving camera, each against the build right before it)", []string{"Mechanism", "How it works", "Measured"}, [][]string{
			{"Half the shading per frame", "Depth and motion stay exact for every pixel; textures and light are done in a checkerboard of four-pixel runs, and the temporal filter keeps the rest. Not the same picture: 33 to 36 dB. --no-half turns it off.", "-23.1% / -18.2%"},
			{"A quarter in a fast turn", "Where everything in a tile moves with the camera alone and motion blur smears it over 12 pixels or more, every other remaining run is left out, too. Missing colours come from the rows or the columns, whichever agree better.", "0% / -10.8%"},
			{"A quarter while standing still", "Where nothing has moved or changed for 48 frames, one run of four pixels in four is shaded and the rest keeps its history. Two checks on the fresh pixels send a tile back to half as soon as a shadow, a reflection or a bullet mark changes it. The picture flickers a quarter as much.", "-8.7% / none"},
			{"Texture rows and FP16 light", "Tiles are plain rows, so one UDOT blends four texels; eight pixels are lit at once.", "-16.2% / -12.1% together"},
			{"Texels fetched a row ahead", "Each group asks memory for what the next shaded run below it will read, eight groups before it is needed. The core waited for texels in 10% of the frame. Same picture to the bit.", "-1.7% / -3.3%; at 120 Hz up to -7.6%"},
			{"Picture rows fetched ahead", "In the full-screen passes a tile has four cache lines per row and the next row lies on another page, so the hardware prefetcher keeps starting over. Motion blur, temporal filter, colour pass and fog mix now ask 4 to 16 rows ahead. The colour pass takes 36% less at 4K. Same picture to the bit.", "720p -0.9 to -1.9%; 1080p -3.5%; 4K -5.9 to -10.4%"},
			{"Aiming blur from planes", "Each pixel looks at 14 others. Their blur radius and squared colours are now worked out once per strip of a tile and kept in FP16 planes in the L1 cache, eight pixels wide, instead of again for every look. 51 dB against the old picture.", "aiming only: -11.0% / -11.5%; 4K -14.6%"},
			{"Collected left-over pixels", "The rim pixels of a triangle wait until eight are together; lanes in use rose from 74% to 90%.", "-7.1% / -4.1%"},
			{"Dearest tiles first", "Each tile notes its time; the next frame starts the slow ones early (up to 400 tiles).", "-1.4% / -2.7 to -4.2%"},
			{"Reuse for still tiles", "Shadows, fog and reflections of a tile in which nothing moved for two frames are redone every other frame. Slowly moving tiles did the same at first (0.7% with a moving camera), but old shadows left black strips along moving edges.", "-3.6% still"},
			{"Waiting cores rest", "After 300 tries a waiting core sleeps in WFE, which leaves more clock to the others.", "-2.3% / -2.4%"},
			{"Cloth work list", "Solver ticks wait on a list that workers empty between phases; a banner gets all 10 passes only when it moves and none when out of sight.", "-0.3% / -5.4% (the skipping)"},
			{"Cloth in the pause", "The solver runs 60 times a second, so at 60 Hz it falls into every frame and took 14% of it. If the last pause was long enough, workers now solve it after the picture is out. Same work, same picture.", "at 60 Hz -15.1% / -12.0%; at 120 Hz -3.3% / -4.0%; none uncapped"},
			{"Half the rays for the wet floor", "Rays start in a chequered half of the cells that changes sides every second frame; the blur after them averages only cells that have one. Rays off the screen stop. 53 dB, no extra flicker.", "-1.2 to -2.8% / -2.4 to -4.2%; 4K -0.5% / -1.4%"},
			{"One core per worker, with a way out", "Six workers woken on six cores often ended up two on one core with another core empty, and a tile lay still for about 3 ms. Each worker now has its own core. If another program takes that core, the waiting thread sees that the worker's processor time stands still and moves it to core 0, which is free. Same picture to the bit.", "720p at 60 Hz: mean -9 to -20%, slowest 1% -32 to -53%; 1080p: mean -2 to -6%; at full speed and 4K no change"},
			{"Texture streaming by workers", "The main thread only lists missing tiles; workers unpack them next to the screen tiles.", "stall 2.6 to 0.003 ms; moving -3.1%"},
		}),
		para("Three phases follow the ten above: phase 11 draws the world effects (bullet marks, floor reflections, light in the air, particles), phase 12 turns solver ticks into the cloth mesh, and phase 13 rebuilds a larger frame when --upscale is given. It saves 45% of a still 4K frame and 35% of a moving one against native, as measured before half shading, which it does not combine with."),
		para("Tried and dropped: banners on a core of their own, 12, 14, 16 or 18 threads instead of 17, one shared pool of cheap tiles, four triangles set up at once, hot loops on 64-byte borders, a single texture sample instead of two, overlapping frames and early occlusion culling."),
	)
}

func uarchRangeSection(ctx context.Context) h.Node {
	return section(ctx, "range-lessons", "What the Range Taught About This Core",
		"Found while building the cloth and cutting the range's frame time in half.",
		plainTable("Later findings on Oryon", []string{"Finding", "Detail"}, [][]string{
			{"SME pays for dense matrices", "The cloth solver runs FMOPA with FP16 in and FP32 out: 1.18 ms for a 10-pass tick on one Prime core against 3.38 ms with FP16 NEON. One job per cluster, because a cluster has one unit."},
			{"PRFM with a register offset is costly", "It walks the page table every time, even for a line just loaded: walks per pixel went from 0.02 to 0.38 and the frame became up to 28% slower. An address in a register plus a constant offset costs nothing."},
			{"Half precision flushes small values", "Below 6e-5 a value becomes zero, and infinity times that zero made white dots in the first version of the grading."},
			{"The last job costs as much as many small ones", "With 17 cores, the end of every phase is spent waiting for one of them. Starting with the jobs that took longest in the frame before cut the shadow phase from 89 to 59 microseconds without touching its inner loop."},
			{"Vertices wait for memory, not for arithmetic", "Transforming four at a time saved 20 of 193 microseconds. No longer storing two arrays that are just another one times 1/z saved 40 more, with the same picture to the bit."},
			{"Where code lies can cost 15%", "The colour pass took 1.27 or 1.45 ms with the very same instructions, depending only on their address. Asking for memory 16 rows ahead instead of 4 made every position equally fast."},
			{"Heat sets the clock", "The same build needs 3.7 ms on a cool machine and 5.4 ms on a hot one. A waiting core that rests in WFE speeds up the busy ones."},
		}),
	)
}
