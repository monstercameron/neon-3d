package ui

import (
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"

	"github.com/monstercameron/GoWebFrameWidgets/ds"
)

var (
	tokenRef = regexp.MustCompile(`--(?:fw|n3d)-[a-z0-9-]+`)
	rawColor = regexp.MustCompile(`#[0-9a-fA-F]{3,8}\b|\brgba?\(|\bhsla?\(`)
	rawSize  = regexp.MustCompile(`\b\d*\.?\d+(?:px|rem|em|ch|vw|vh)\b`)
	styleSrc = regexp.MustCompile(`(?s)(?:css\.Decls|\bsheet)\(\s*(?:"[^"]*"|` + "`[^`]*`" + `)`)
	fillSrc  = regexp.MustCompile(`"(#[0-9a-fA-F]{3,8}|rgba?\([^"]*)"`)
)

// Every token the site names must exist: a var() of an unknown token makes the
// whole declaration invalid, which once left every section with no padding.
func TestTokensExistAndStylesUseOnlyTokens(t *testing.T) {
	known := map[string]bool{}
	for _, set := range [][]ds.Token{ds.Fixed(), ds.Themed(), theme.Extra} {
		for _, tok := range set {
			known[tok.Name] = true
		}
	}
	files, err := filepath.Glob("*.go")
	if err != nil {
		t.Fatal(err)
	}
	for _, f := range files {
		if strings.HasSuffix(f, "_test.go") {
			continue
		}
		raw, err := os.ReadFile(f)
		if err != nil {
			t.Fatal(err)
		}
		src := string(raw)
		for _, name := range tokenRef.FindAllString(src, -1) {
			if !known[name] && !strings.HasSuffix(name, "-") {
				t.Errorf("%s: there is no token %s", f, name)
			}
		}
		for _, decl := range styleSrc.FindAllString(src, -1) {
			if m := rawColor.FindString(decl); m != "" {
				t.Errorf("%s: raw colour %q in %s", f, m, decl)
			}
			if m := rawSize.FindString(decl); m != "" {
				t.Errorf("%s: raw length %q in %s", f, m, decl)
			}
		}
		for _, m := range fillSrc.FindAllStringSubmatch(src, -1) {
			t.Errorf("%s: raw SVG colour %s", f, m[1])
		}
	}
}

func TestSplitClauses(t *testing.T) {
	intro, c, tail := splitClauses("Wins: (1) A: a (x); (2) b. (3) c. Result: done.")
	if intro != "Wins:" || len(c) != 3 || c[0] != "A: a (x)" || c[1] != "b." || c[2] != "c." || tail != "Result: done." {
		t.Fatalf("got %q %q %q", intro, c, tail)
	}
}
