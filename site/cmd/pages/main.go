//go:build js && wasm

// Command pages mounts the NEON-3D thesis and causal optimization precedence
// report for static GitHub Pages hosting using hash-based routing.
package main

import (
	"github.com/monstercameron/GoWebFrameWerks/router"

	"site/ui"
)

func main() {
	a := ui.NewApp(router.WithHashMode())
	_ = a.Mount("#app")
}
