package ui

import (
	"strings"
	"testing"
)

// Every phase button must visibly change the map on both chips.
func TestPhaseOverlayTellsPhasesApart(t *testing.T) {
	for _, spec := range []topoChipSpec{buildN1XTopologySpec(), buildOryonTopologySpec(), buildM4TopologySpec()} {
		seen := map[string]bool{}
		for _, phase := range []string{"all", "geom", "p4", "post720", "post4k"} {
			text := phaseReadout(spec, phase)
			if seen[text] || strings.HasPrefix(text, ":") || strings.Contains(text, ": 0 of") {
				t.Errorf("%s %s: %q", spec.Key, phase, text)
			}
			seen[text] = true
		}
	}
}
