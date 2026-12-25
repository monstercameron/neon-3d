package ui

import (
	"context"
	"slices"
	"strconv"

	"github.com/monstercameron/GoWebFrameWerks/h"
	"github.com/monstercameron/GoWebFrameWerks/rx"
	"github.com/monstercameron/GoWebFrameWidgets/kit"
	"github.com/monstercameron/GoWebFrameWidgets/widgets"
)

// section is one page section: a second-level title, its lead and the blocks under it.
func section(ctx context.Context, id, title, lead string, items ...func(context.Context) h.Node) h.Node {
	head := func(ctx context.Context) h.Node {
		return widgets.PageHeader(ctx, widgets.PageHeaderOpts{Title: kit.Lit(title), Lead: kit.Lit(lead), HeadingLevel: 2})
	}
	return h.Section(
		h.ID(id),
		sectionPadStyle.Sheet(),
		widgets.Stack(ctx, widgets.StackOpts{Gap: widgets.GapLG, Items: append([]func(context.Context) h.Node{head}, items...)}),
	)
}

// picture is a screenshot with its caption. width and height are those of the file.
func picture(src, alt, caption string, width, height int) func(context.Context) h.Node {
	return func(context.Context) h.Node {
		return h.Figure(
			figureStyle.Sheet(),
			h.Img(
				heroImgStyle.Sheet(),
				h.Src(src),
				h.Alt(alt),
				h.Attr("width", strconv.Itoa(width)),
				h.Attr("height", strconv.Itoa(height)),
				h.Attr("loading", "lazy"),
			),
			h.Figcaption(mutedNoteStyle.Sheet(), h.T(caption)),
		)
	}
}

func para(text string) func(context.Context) h.Node {
	return func(context.Context) h.Node { return prose(text) }
}

// plainTable shows rows of text; the first cell of each row is its header.
func plainTable(title string, columns []string, rows [][]string) func(context.Context) h.Node {
	return func(ctx context.Context) h.Node {
		cols := make([]widgets.Column[[]string], len(columns))
		for i, name := range columns {
			cols[i] = widgets.Column[[]string]{ID: "c" + strconv.Itoa(i), Title: kit.Lit(name), RowHeader: i == 0, Value: func(r []string) string { return r[i] }}
		}
		return widgets.DataTable(ctx, widgets.DataTableOpts[[]string]{
			Title:   kit.Lit(title),
			Rows:    rx.NewEqual(rows, func(a, b [][]string) bool { return slices.EqualFunc(a, b, slices.Equal[[]string]) }),
			Key:     func(r []string) string { return r[0] },
			Striped: true,
			Columns: cols,
		})
	}
}
