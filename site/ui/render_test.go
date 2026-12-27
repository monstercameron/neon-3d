//go:build !js

package ui

import (
	"strings"
	"testing"

	"github.com/monstercameron/GoWebFrameWerks/testkit"
)

func TestHomeIncludesYouTubeIframeAndZerolangPageRenders(t *testing.T) {
	a := NewApp()
	home := testkit.RenderSSR(t, a, "/")
	if home.Status != 200 {
		t.Fatalf("GET / status = %d", home.Status)
	}
	if !strings.Contains(home.HTML, `<iframe src="https://www.youtube-nocookie.com/embed/Lf5R0FY-6zA?rel=0"`) {
		t.Fatalf("home page missing embedded YouTube iframe")
	}

	zl := testkit.RenderSSR(t, a, "/zerolang")
	if zl.Status != 200 {
		t.Fatalf("GET /zerolang status = %d", zl.Status)
	}
	if !strings.Contains(zl.HTML, "vercel-labs/zerolang") || !strings.Contains(zl.HTML, "neon3d_m0_smoke.hex") {
		t.Fatalf("/zerolang page missing expected content")
	}
}

func TestM4AndComparePagesRender(t *testing.T) {
	a := NewApp()
	for path, want := range map[string][]string{
		"/m4":      {"Apple M4: the engine as a Mac program", "Faults found on the way", "265,520 bytes", "Matrix unit: the same work on more cores"},
		"/compare": {"Stock Arm, Oryon and Apple M4", "Where the machine code differs", "What is not equal here", "Qualcomm Oryon, 17 threads"},
	} {
		page := testkit.RenderSSR(t, a, path)
		if page.Status != 200 {
			t.Fatalf("GET %s status = %d", path, page.Status)
		}
		for _, w := range want {
			if !strings.Contains(page.HTML, w) {
				t.Errorf("%s does not say %q", path, w)
			}
		}
	}
	for _, s := range compareLadder {
		if len(s.Points) != len(compareSizes) {
			t.Errorf("ladder %s has %d points for %d sizes", s.Key, len(s.Points), len(compareSizes))
		}
	}
	if len(comparePhaseOryon) != len(comparePhaseLabels) || len(comparePhaseM4) != len(comparePhaseLabels) {
		t.Error("a phase has no value")
	}
}
