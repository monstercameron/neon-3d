//go:build !js

// Command export rebuilds the GitHub Pages bundle in docs/ and adds the boot
// splash. fw export writes index.html from a template of its own, so anything
// put there by hand is lost on the next export; this command puts it back.
//
//	cd site && go run ./cmd/export            # build, export, splash, prune
//	cd site && go run ./cmd/export -skip-fw   # splash and prune an existing export
//
// It finds fw on the PATH, in $FW, or through -fw. Running it twice is safe.
package main

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"html"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"sort"
	"strings"

	"github.com/monstercameron/GoWebFrameWidgets/ds"
)

const (
	pageTitle = "NEON-3D · Are We Ready to Ditch Programming Languages?"
	pageDesc  = "NEON-3D is a 210.5 KiB AArch64 3D engine that draws every frame on the CPU, emitted as machine code with no compiler and no GPU. This report shows how it works and what was measured."

	begin = "<!-- n3d-splash -->"
	end   = "<!-- /n3d-splash -->"
)

func main() {
	fw := flag.String("fw", envOr("FW", "fw"), "path of the fw command")
	out := flag.String("out", filepath.Join("..", "docs"), "the published folder")
	config := flag.String("config", "fw.pages.json", "the fw configuration")
	skip := flag.Bool("skip-fw", false, "keep the export that is there; only add the splash and prune")
	flag.Parse()
	if err := run(*fw, *config, *out, *skip); err != nil {
		fmt.Fprintln(os.Stderr, "export:", err)
		os.Exit(1)
	}
}

func envOr(name, fallback string) string {
	if v := os.Getenv(name); v != "" {
		return v
	}
	return fallback
}

func run(fw, config, out string, skip bool) error {
	if !skip {
		for _, args := range [][]string{
			{"build", "--config", config, "--profile", "release"},
			{"export", "--config", config, "--target", "github-pages", "--out", out},
		} {
			cmd := exec.Command(fw, args...)
			cmd.Stdout, cmd.Stderr = os.Stdout, os.Stderr
			if err := cmd.Run(); err != nil {
				return fmt.Errorf("fw %s: %w", args[0], err)
			}
		}
	}

	dist, err := distDir(config)
	if err != nil {
		return err
	}
	assets, err := builtAssets(dist)
	if err != nil {
		return err
	}
	head, body, err := splash("splash", filepath.Join(dist, assets.Wasm+".gz"))
	if err != nil {
		return err
	}
	index := filepath.Join(out, "index.html")
	page, err := os.ReadFile(index)
	if err != nil {
		return err
	}
	for _, name := range []string{assets.Wasm, assets.WasmExec, assets.Loader} {
		if !strings.Contains(string(page), "/"+name) {
			return fmt.Errorf("%s does not load %s: the export and the build do not match", index, name)
		}
	}
	next, err := inject(string(page), head, body)
	if err != nil {
		return err
	}
	if err := os.WriteFile(index, []byte(next), 0o644); err != nil {
		return err
	}
	// GitHub Pages must not run Jekyll, which would drop the _fw folder.
	if err := os.WriteFile(filepath.Join(out, ".nojekyll"), nil, 0o644); err != nil {
		return err
	}
	removed, err := prune(filepath.Join(out, "_fw", "assets"), assets)
	if err != nil {
		return err
	}
	for _, name := range removed {
		fmt.Println("removed superseded", name)
	}
	fmt.Println("wrote", index, "with the splash, for", assets.Wasm)
	return nil
}

func distDir(config string) (string, error) {
	raw, err := os.ReadFile(config)
	if err != nil {
		return "", err
	}
	var c struct {
		App struct {
			OutDir string `json:"outDir"`
		} `json:"app"`
	}
	if err := json.Unmarshal(raw, &c); err != nil {
		return "", fmt.Errorf("%s: %w", config, err)
	}
	if c.App.OutDir == "" {
		return "", fmt.Errorf("%s has no app.outDir", config)
	}
	return c.App.OutDir, nil
}

type assetNames struct{ Wasm, WasmExec, Loader string }

func builtAssets(dist string) (assetNames, error) {
	raw, err := os.ReadFile(filepath.Join(dist, "fw-manifest.json"))
	if err != nil {
		return assetNames{}, err
	}
	var m struct{ Assets assetNames }
	if err := json.Unmarshal(raw, &m); err != nil {
		return assetNames{}, err
	}
	if m.Assets.Wasm == "" || m.Assets.WasmExec == "" || m.Assets.Loader == "" {
		return assetNames{}, errors.New("fw-manifest.json does not name the wasm, wasm_exec and loader files")
	}
	return m.Assets, nil
}

// splash returns the markup for the end of the head and the start of the body.
func splash(dir, wasmGz string) (head, body string, err error) {
	var part [3]string
	for i, name := range []string{"splash.css", "splash.html", "splash.js"} {
		raw, err := os.ReadFile(filepath.Join(dir, name))
		if err != nil {
			return "", "", err
		}
		part[i] = strings.TrimSpace(strings.ReplaceAll(string(raw), "\r\n", "\n"))
	}
	sheet, markup, script := part[0], part[1], part[2]
	tokens, err := tokenCSS(sheet)
	if err != nil {
		return "", "", err
	}
	gz, err := os.Stat(wasmGz)
	if err != nil {
		return "", "", err
	}
	markup = strings.NewReplacer(
		"{{SIZE}}", fmt.Sprintf("%.1f MiB", float64(gz.Size())/(1<<20)),
		"{{MARK}}", mark("currentColor", "var(--fw-border-strong)", "var(--fw-red)"),
	).Replace(markup)

	light, dark := resolver(false), resolver(true)
	icon := mark(light("--fw-red"), dark("--fw-border-strong"), dark("--fw-fg"))
	icon = strings.Replace(icon, "<svg ", `<svg xmlns="http://www.w3.org/2000/svg" `, 1)
	head = strings.Join([]string{
		`<meta name="description" content="` + html.EscapeString(pageDesc) + `">`,
		`<meta name="theme-color" media="(prefers-color-scheme: light)" content="` + light("--fw-bg") + `">`,
		`<meta name="theme-color" media="(prefers-color-scheme: dark)" content="` + dark("--fw-bg") + `">`,
		`<link rel="icon" href="data:image/svg+xml,` + url.PathEscape(icon) + `">`,
		"<style>\n" + fontFaces + tokens + sheet + "\n</style>",
	}, "\n")
	return head, markup + "\n<script>\n" + script + "\n</script>", nil
}

// fontFaces are the two faces the splash shows; the app declares the same files.
const fontFaces = `@font-face { font-family: "Barlow Condensed"; font-weight: 600; font-display: swap; src: url("./fonts/barlow-condensed-latin-600-normal.woff2") format("woff2"); }
@font-face { font-family: "Barlow"; font-weight: 400; font-display: swap; src: url("./fonts/barlow-latin-400-normal.woff2") format("woff2"); }
`

// mark is the site's N on a 4x4 tile grid (brandMark in ui/layout.go).
func mark(ink, rest, signal string) string {
	var b strings.Builder
	b.WriteString(`<svg viewBox="0 0 31 31" aria-hidden="true">`)
	for y, row := range []string{"#..#", "#o.#", "#.o#", "#..#"} {
		for x, c := range row {
			fill := map[rune]string{'#': ink, '.': rest, 'o': signal}[c]
			fmt.Fprintf(&b, `<rect x="%d" y="%d" width="7" height="7" fill="%s"/>`, x*8, y*8, fill)
		}
	}
	b.WriteString("</svg>")
	return b.String()
}

var (
	tokenRef  = regexp.MustCompile(`var\((--fw-[a-z0-9-]+)`)
	rawLength = regexp.MustCompile(`(?:^|[\s(:,-])\d*\.?\d+(?:px|rem|ms|s)\b`)
	rawColour = regexp.MustCompile(`#[0-9a-fA-F]{3,8}\b|\b(?:rgb|hsl|oklch)a?\(`)
	comment   = regexp.MustCompile(`(?s)/\*.*?\*/`)
)

func allTokens() map[string]ds.Token {
	all := map[string]ds.Token{}
	for _, t := range append(append([]ds.Token(nil), ds.Themed()...), ds.Fixed()...) {
		all[t.Name] = t
	}
	return all
}

// tokenCSS declares, on the splash alone, every token the sheet needs, in the
// same modes as the app: the saved choice, else the system's preference.
func tokenCSS(sheet string) (string, error) {
	code := comment.ReplaceAllString(sheet, "")
	if raw := rawLength.FindString(code); raw != "" {
		return "", fmt.Errorf("splash.css: raw length %q; use a --fw-* token", strings.TrimSpace(raw))
	}
	if raw := rawColour.FindString(code); raw != "" {
		return "", fmt.Errorf("splash.css: raw colour %q; use a --fw-* token", raw)
	}
	all, need := allTokens(), map[string]bool{}
	var missing []string
	var visit func(css string)
	visit = func(css string) {
		for _, m := range tokenRef.FindAllStringSubmatch(css, -1) {
			name := m[1]
			if need[name] {
				continue
			}
			need[name] = true
			t, ok := all[name]
			if !ok {
				missing = append(missing, name)
				continue
			}
			visit(t.Light + t.Dark)
		}
	}
	visit(code + "var(--fw-red)var(--fw-color-scheme)var(--fw-border-strong)")
	if len(missing) > 0 {
		return "", fmt.Errorf("the splash uses tokens the design system does not have: %s", strings.Join(missing, ", "))
	}
	names := make([]string, 0, len(need))
	for name := range need {
		names = append(names, name)
	}
	sort.Strings(names)

	var light, dark strings.Builder
	for _, name := range names {
		t := all[name]
		fmt.Fprintf(&light, " %s: %s;", name, t.Light)
		if t.Dark != t.Light {
			fmt.Fprintf(&dark, " %s: %s;", name, t.Dark)
		}
	}
	return ".n3d-splash {" + light.String() + " color-scheme: var(--fw-color-scheme); }\n" +
		"@media (prefers-color-scheme: dark) { .n3d-splash:not([data-mode=\"light\"]) {" + dark.String() + " } }\n" +
		".n3d-splash[data-mode=\"dark\"] {" + dark.String() + " }\n", nil
}

// resolver looks a colour token up to its literal value, for the places in the
// head that cannot use var().
func resolver(dark bool) func(string) string {
	all := allTokens()
	var value func(name string) string
	value = func(name string) string {
		v := all[name].Light
		if dark {
			v = all[name].Dark
		}
		if m := tokenRef.FindStringSubmatch(v); m != nil {
			return value(m[1])
		}
		return v
	}
	return value
}

var titleTag = regexp.MustCompile(`<title>[^<]*</title>`)

// inject puts the splash into the exported page, replacing one that is there.
// It fails when the template no longer has the places it relies on.
func inject(page, head, body string) (string, error) {
	old := regexp.MustCompile(`(?s)` + regexp.QuoteMeta(begin) + `.*?` + regexp.QuoteMeta(end) + `\n?`)
	page = old.ReplaceAllLiteralString(page, "")
	if n := len(titleTag.FindAllString(page, -1)); n != 1 {
		return "", fmt.Errorf("the exported index.html has %d <title> tags, want 1: did fw export change its template?", n)
	}
	page = titleTag.ReplaceAllLiteralString(page, "<title>"+html.EscapeString(pageTitle)+"</title>")
	for anchor, add := range map[string]string{
		"</head>":  begin + "\n" + head + "\n" + end + "\n</head>",
		"<body>\n": "<body>\n" + begin + "\n" + body + "\n" + end + "\n",
	} {
		if n := strings.Count(page, anchor); n != 1 {
			return "", fmt.Errorf("the exported index.html has %q %d times, want 1: did fw export change its template?", anchor, n)
		}
		page = strings.Replace(page, anchor, add, 1)
	}
	return page, nil
}

var hashed = regexp.MustCompile(`^(app\.[0-9a-f]+\.wasm|loader\.[0-9a-f]+\.js|wasm_exec\.[0-9a-f]+\.js)(\.br|\.gz)?$`)

// prune deletes earlier builds of the three hashed files, and nothing else.
func prune(dir string, keep assetNames) ([]string, error) {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil, err
	}
	var removed []string
	for _, e := range entries {
		m := hashed.FindStringSubmatch(e.Name())
		if m == nil || m[1] == keep.Wasm || m[1] == keep.WasmExec || m[1] == keep.Loader {
			continue
		}
		if err := os.Remove(filepath.Join(dir, e.Name())); err != nil {
			return removed, err
		}
		removed = append(removed, e.Name())
	}
	return removed, nil
}
