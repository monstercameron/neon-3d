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
