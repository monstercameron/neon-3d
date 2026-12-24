//go:build js && wasm

package main

import (
	"site/ui"
)

func main() {
	a := ui.NewApp()
	_ = a.Mount("#app")
}
