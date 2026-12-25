//go:build !js

package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

const template = "<!doctype html>\n<html lang=\"en\">\n<head>\n  <title>GoWebFrameWerks</title>\n</head>\n<body>\n  <div id=\"app\"></div>\n</body>\n</html>\n"

func TestInject(t *testing.T) {
	once, err := inject(template, "HEAD", "BODY")
	if err != nil {
		t.Fatal(err)
	}
	if twice, err := inject(once, "HEAD", "BODY"); err != nil || twice != once {
		t.Errorf("a second run changed the page (err %v):\n%s", err, twice)
	}
	if !strings.Contains(once, pageTitle) || strings.Index(once, "BODY") > strings.Index(once, `id="app"`) {
		t.Errorf("wrong page:\n%s", once)
	}
	for _, broken := range []string{strings.Replace(template, "<body>", "<body class=x>", 1), strings.Replace(template, "</head>", "", 1), ""} {
		if _, err := inject(broken, "HEAD", "BODY"); err == nil {
			t.Errorf("a template without its anchors must fail: %q", broken)
		}
	}
}

func TestSplashUsesOnlyTokens(t *testing.T) {
	sheet, err := os.ReadFile(filepath.Join("..", "..", "splash", "splash.css"))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := tokenCSS(string(sheet)); err != nil {
		t.Error(err)
	}
	for _, bad := range []string{"a { gap: 4px }", "a { color: #fff }", "a { color: rgba(0,0,0,1) }", "a { gap: var(--fw-space-6) }", "a { transition: opacity 200ms }"} {
		if _, err := tokenCSS(bad); err == nil {
			t.Errorf("accepted %q", bad)
		}
	}
}

func TestPruneKeepsTheCurrentBuildAndOtherFiles(t *testing.T) {
	dir := t.TempDir()
	for _, name := range []string{"app.aaa.wasm", "app.bbb.wasm", "app.bbb.wasm.gz", "loader.ccc.js", "loader.ddd.js", "wasm_exec.eee.js", "notes.txt"} {
		if err := os.WriteFile(filepath.Join(dir, name), nil, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	removed, err := prune(dir, assetNames{Wasm: "app.aaa.wasm", Loader: "loader.ccc.js", WasmExec: "wasm_exec.eee.js"})
	if err != nil || strings.Join(removed, " ") != "app.bbb.wasm app.bbb.wasm.gz loader.ddd.js" {
		t.Errorf("removed %v, err %v", removed, err)
	}
}
