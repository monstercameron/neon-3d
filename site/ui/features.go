package ui

import (
	"context"

	"github.com/monstercameron/GoWebFrameWerks/h"
)

// Every entry below was found in the emitters (scripts/emit_*.py) or the range script, not only in prose.
// "Range" = the first-person shooting range; "Oryon" = the Linux build for the Qualcomm laptop;
// "showroom" = the turntable scenes (Ferrari, soldier, cars).

type featureGroup struct {
	Title string
	Items []string
}

var featureGroups = []featureGroup{
	{"Lighting", []string{
		"Physically based shading: GGX highlights and roughness-aware Fresnel",
		"One key light, plus up to 20 scripted point lamps culled per screen tile",
		"A light probe of the room itself for ambient light and reflections, four roughness levels (range)",
		"A procedural studio HDR environment as sky and reflections (showroom)",
		"Emissive surfaces (--emissive, part of --fx-ultra)",
		"Volumetric beams under the lamps, shadow shafts included (range, Oryon)",
		"Screen-space reflections in the wet floor (range)",
		"Muzzle flash and explosions light the room",
	}},
	{"Shadows and occlusion", []string{
		"1024 x 1024 shadow map for the key light, soft edges from a 16-tap filter; the point lamps cast none",
		"The hall's unmoving shadows are drawn once and kept (range)",
		"Ground-truth ambient occlusion at half resolution (--gtao, part of --fx-ultra)",
		"Screen-space contact shadows towards the key light (range, Oryon)",
		"Occlusion from the material maps, and self-shadowing of surface relief (relief: range)",
	}},
	{"Materials", []string{
		"Albedo, roughness, metalness, occlusion, normal and height maps",
		"Normal mapping",
		"Parallax occlusion mapping (range)",
		"A second detail layer at four times the density for surfaces within reach (range)",
		"Highlights widened where normals change from pixel to pixel, against sparkle (range)",
		"Fabric shading for the banners: grazing-light pile, light through the weave, two sides",
	}},
	{"Textures and filtering", []string{
		"8192 x 8192 virtual texture, streamed from disk in 256 x 256 tiles (range)",
		"Bilinear filtering and mipmaps, dithered between levels",
		"Anisotropic filtering (range)",
	}},
	{"Geometry, animation and cloth", []string{
		"Tile-based deferred rendering: a 64 x 64 visibility buffer, each visible pixel shaded once",
		"Clipping at the near plane",
		"Skeletal skinning with four bones per vertex and interpolated keyframes",
		"Per-pixel motion vectors for moving and animated things",
		"Phong tessellation (--tess, --tess-id)",
		"Level of detail for dense models far away (--lod, showroom only)",
		"Cloth solved by a neural network, smoothed to a B-spline surface (range)",
	}},
	{"Anti-aliasing and time", []string{
		"Temporal anti-aliasing with a jittered camera (off with --no-taa)",
		"Edge anti-aliasing in moving parts of the picture (range, Oryon)",
		"Half of the picture shaded per frame, the other half from history (range, Oryon; off with --no-half)",
		"A quarter of the picture shaded where motion blur hides the rest (range, Oryon)",
		"A quarter of the picture shaded where nothing moves or changes (range, Oryon)",
		"Temporal upscaling from a smaller frame (--upscale 1.35 to 3, off by default)",
	}},
	{"Post effects", []string{
		"HDR bloom from a three-level Kawase pyramid",
		"ACES tone mapping",
		"Motion blur along the motion vectors, with a shorter shutter in first person",
		"Depth of field with a thin-lens blur (--dof, --focus, --aperture; on while aiming)",
		"Film grades with halation (--grade, --exposure, --contrast, --sat, --vignette, --grade-split)",
		"Contrast-adaptive sharpening, chromatic aberration and film grain (--cas, --ca, --grain)",
		"A shock front that bends the picture as it travels (range)",
	}},
	{"Particles and marks", []string{
		"Sparks, dust, smoke, fire, splinters, flakes and shards",
		"Muzzle flash with a new shape on every shot",
		"Bullet marks with relief that change the lit surface and ride on what was hit (range)",
		"Scorch marks and holes in the cloth (range)",
	}},
	{"Glass and transparency", []string{
		"Glass that bends what stands behind it, taken from the previous frame, one layer deep (range)",
		"Blended particles; there is no general sorting of transparent surfaces",
	}},
	{"Output and scaling", []string{
		"Any window size (--res), field of view (--fov) and thread count (-j)",
		"Presented through a shared-memory Wayland window or a Win32 window, never a GPU",
		"On-screen score, ammunition and crosshair (range)",
		"Headless picture and benchmark runs (--ppm, --seq, --bench)",
	}},
}

var (
	featureGridStyle = sheet("display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, var(--fw-size-col-widget)), 1fr)); gap: var(--fw-space-lg)")
	featureListStyle = sheet("display: grid; gap: var(--fw-space-xs); margin: 0; padding-inline-start: var(--fw-space-md); line-height: var(--fw-leading-normal)")
	featureHeadStyle = sheet("margin-block: 0 var(--fw-space-sm); font-size: var(--fw-text-base); color: var(--n3d-page)")
)

func featureSection(ctx context.Context) h.Node {
	return section(ctx, "features", "What It Renders",
		"All of it on the CPU. Range means the first-person shooting range, showroom the turntable scenes. Every path below — including all 15 rebuilt-range modules, streamed 8K textures, 7 neural cloth banners, quarter-rate motion-blur shading, and 1075077/61f0a40 detail-skip, load_f32, and still quarter-shading — is built and verified on both Qualcomm Oryon (Linux) and NVIDIA N1X (Windows 11 ARM64).",
		func(context.Context) h.Node {
			cells := []h.Item{featureGridStyle.Sheet()}
			for _, g := range featureGroups {
				items := []h.Item{featureListStyle.Sheet()}
				for _, text := range g.Items {
					items = append(items, h.Li(h.T(text)))
				}
				cells = append(cells, h.Div(h.H3(featureHeadStyle.Sheet(), h.T(g.Title)), h.Ul(items...)))
			}
			return h.Div(cells...)
		},
	)
}
