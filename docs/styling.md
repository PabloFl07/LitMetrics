# Styling

How the app gets its look: the theme, the stylesheets and what links them to the pages. It covers
`ui/theme.toml`, `ui/theme.py`, `ui/style.py`, `ui/styles/` and `.streamlit/config.toml`.

## Overview

```
ui/theme.toml ──► Streamlit (theme.base)      its own widgets
      │
      └────────► ui/theme.py ─┬─► css_variables()   --lm-*: light-dark(<light>, <dark>)
                              └─► chart_colors(), compare_colors(), chart_theme()   ECharts

pages ──► style.box("<part>") ──► class st-key-lm-<part> ◄── ui/styles/*.css
                                                              │
app.py ──► style.apply()  (every rerun) ──► one <style> block: variables + stylesheets
```

There is one look, in light and dark mode. It has two layers:

| Layer | Where | Sets |
| --- | --- | --- |
| Theme | `ui/theme.toml` | Every color (both modes), font, size and radius |
| Stylesheets | `ui/styles/*.css` | Only what the theme has no option for |

The look: a navy top bar in both modes, a white sidebar, a gray page with white bordered cards and
no shadows. Figtree for text, Roboto Mono for data. Night navy (`#13233F`) is the strong color: the
top bar, primary buttons, the option selected, the bars of a chart. Amber (`#F2A93B`) only marks:
the line under the active page and tab, the bar under the pointer.

## Theme

`litmetrics` passes the theme as an absolute `--theme.base`: Streamlit only reads
`.streamlit/config.toml` from the folder it starts in. The `base` written there points to the same
file, for a plain `streamlit run` from the project root. Any other theme key in `config.toml`
would override the theme, so it has none (`tests/unit/test_cli.py`).

Streamlit reads the theme when it starts: restart the app after editing it.

Three choices in the file that are not obvious:

- **`backgroundColor` is the white of the cards, not the gray of the page.** Streamlit draws
  inputs, secondary buttons, dialogs and the cells of tables with it, and a table is a canvas CSS
  cannot reach. The gray page is `dataframeHeaderBackgroundColor`, painted by `frame.css`.
- **`baseFontSize` is 16**, so Streamlit's controls (0.875rem) come out at 14 px. `frame.css` takes
  running text down to 14 px too.
- **Colors are written as `#rrggbb`.** `theme.color` raises `ValueError` for anything else, or for
  a missing one: mixing colors for the charts needs the three channels.

### CSS variables

`theme.CSS_COLORS` maps each variable to a theme option. Python derives no tones.

| Variable | Theme option | Use |
| --- | --- | --- |
| `--lm-accent` | `primaryColor` | What is selected |
| `--lm-accent-text` | `linkColor` | Accent as text, focus ring |
| `--lm-accent-soft` | `blueBackgroundColor` | Hover, the row picked, counters |
| `--lm-highlight` | `orangeColor` | Line under the active page and tab |
| `--lm-page` | `dataframeHeaderBackgroundColor` | Gray behind the cards |
| `--lm-surface` | `backgroundColor` | Cards, bars, inputs |
| `--lm-well` | `codeBackgroundColor` | Quiet zones inside a card |
| `--lm-text`, `--lm-text-muted` | `textColor`, `dataframeHeaderTextColor` | Text |
| `--lm-border`, `--lm-line` | `borderColor`, `dataframeBorderColor` | Edge of a card, lines inside it |
| `--lm-success`, `--lm-warning` | `greenColor`, `yellowColor` | Dots |
| `--lm-side-b-text` | `yellowTextColor` | Text of side B of Compare |
| `--lm-font`, `--lm-font-mono` | `font`, `codeFont` | Family only, without its URL |

Values used by several stylesheets and made from these (`--lm-border-strong`, `--lm-bar`) are at
the top of `frame.css`, with `color-mix`.

`light-dark()` follows `color-scheme`. Streamlit sets it on the app but not on what it draws
outside it (dialogs, popovers, lists of options), so `style.apply` also sets it on `:root`. The top
bar sets it to `light` for itself: it looks the same in both modes.

## Linking a page to its CSS

`style.box` is the only way to give the stylesheets something of ours to target:

```python
with style.box("verdict"):                          # .st-key-lm-verdict
with style.box("switch", "kind"):                   # .st-key-lm-switch--kind
with style.box("rule", "general-3", state="off"):   # .st-key-lm-rule--off--general-3
with style.card("missing_by_column"):               # .st-key-lm-card--missing_by_column
```

- The **part** says what the element is. `style.Part` lists them all, so a misspelled one is a type
  error, and the list is the index of what our CSS can reach.
- The **name** tells apart boxes of the same part on one page. CSS never depends on it.
- The **state** (`style.State`) draws the part another way: a rule turned off, the row picked.

Keys of widgets (`viz_chart`, `clean_ruleset_box`) are for session state and tests. CSS does not
use them, so a page can rename them freely.

### Adding a part

1. Use the theme, or a part that exists (`card`, `headline`, `switch`), if it does the job.
2. Add the name to `Part` in `ui/style.py`, under its page.
3. Draw the element inside `style.box("<part>")`.
4. Write its rule in the stylesheet of its page, under a `/* ---------- <part> */` heading.

`tests/unit/ui/test_style.py` fails when a part is only on one side.

## Stylesheets

Loaded in the order of `style.STYLESHEETS`, and read once per process: restart the app after
editing one. A new file goes in that tuple.

| File | Holds |
| --- | --- |
| `frame.css` | Top bar, sidebar, page, running text, keyboard focus |
| `widgets.css` | Streamlit widgets, the same on every page: tabs, buttons, pills, badges, numbers |
| `parts.css` | Parts any page can use: `card`, `headline`, `switch`, `measures`, `row` |
| `cleaning.css`, `compare.css`, `visualization.css` | Parts of one page |

Rules:

- Only what the theme has no option for.
- Colors only through `var(--lm-*)`: no hex, no `rgb()`.
- Our elements by part. Streamlit's by `data-testid`, ARIA, `data-variant` or its named classes
  (`.stMarkdownBadge`, `.stLogo`). Never `.st-emotion-cache-*`: they change on every release.
- `!important` only over a `style` attribute. The one case is the size of badges.
- A selector that depends on the position of an element (`> div > div`) only where nothing else
  reaches it, with a comment. They are in `cleaning.css` (the metrics of the side panel, the header
  of an expander, the box of a selectbox).

### After upgrading Streamlit

None of what we target in Streamlit is a public API, and a rule without an element gives no error.
Run the browser check of the `verify` skill, with and without `--dark`, and look at every page.
What is easy to get wrong in 1.66:

- A tab is a `div[data-testid="stTab"]`, not a button. Its line is
  `.react-aria-SelectionIndicator`.
- Pills and segmented controls are `button[data-variant="pills"]` and
  `button[data-variant="segmented_control"]`. The one selected has `aria-checked` with a single
  choice, `aria-pressed` with several.
- A badge is a `span.stMarkdownBadge` with no test id.

## Charts

A chart is a canvas and cannot read CSS variables. Builders in `ui/charts/` take the hex colors of
the active mode from `theme.chart_colors()`, and `echarts.show` applies `theme.chart_theme()` (series
colors, font, tooltip). A chart with one series has a navy tooltip; with several, the tooltip has
the color of the card, so the dot of each series can be seen.

## Accessibility

`tests/unit/ui/test_theme.py` checks WCAG AA in both modes: 4.5:1 for text, muted text, links,
badges and white on the accent; 3:1 for the marks of charts.
