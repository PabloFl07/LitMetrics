# Cache and session state

How litmetrics keeps data between reruns, pages, browser tabs and page reloads. It covers
`ui/cache.py`, `ui/state/`, `core/library.py` and the code that connects them
(`ui/reading.py`, `ui/sidebar.py`, `app.py`).

`docs/data-loading.md` follows one file from the uploader to the active dataset;
`docs/performance.md` has the rules R-C1 to R-C6 behind the cache. This document is about the
model as a whole: what lives where, how long it lives, and who can see it.

## Two layers

```
                    server process (one per `uv run litmetrics`)
┌──────────────────────────────────────────────────────────────────────────┐
│  CACHE: shared by every session                         ui/cache.py      │
│                                                                          │
│   st.cache_resource ─► DatasetLibrary (core/library.py)                  │
│                          dataset_id ─► LibraryEntry(dataset, schema,     │
│                                               part, loaded_at, file)     │
│                          LRU, LoadConfig.cache_max_datasets (5)          │
│                                                                          │
│   st.cache_data ─────► Profile and chart results (aggregates), keyed by  │
│                          dataset_id or view_id                           │
└──────────────────────────────────────────────────────────────────────────┘
          ▲  same objects, no copy                ▲
          │                                       │
┌─────────┴──────────────────────┐   ┌────────────┴───────────────────────┐
│ SESSION A (browser tab)        │   │ SESSION B (another tab or user)    │
│ st.session_state  ui/state/    │   │ st.session_state                   │
│  dataset, dataset_id ──────────┼─► │  dataset, dataset_id               │
│  schema, skipped_columns, w_*  │   │  ...                               │
│  multipart (file bytes), part  │   │                                    │
└────────────────────────────────┘   └────────────────────────────────────┘
```

| | Cache (`ui/cache.py`) | Session state (`ui/state/`) |
|---|---|---|
| Holds | Every dataset read (library) and every Profile result | Which dataset this tab is using, and the user's choices about it |
| Scope | The server process: every tab and every user | One browser session (one tab, one connection) |
| Survives a rerun / page change | Yes | Yes |
| Survives a page reload (F5) | Yes | **No**: a new session starts empty |
| Survives a server restart | No | No |
| Bounded by | `max_entries` / library size, least recently used dropped | The life of the session |
| Key | `dataset_id` (content hash) or `view_id` | One `Slot` per key, in `ui/state/` |

The split follows one idea: **the data is shared, the choices are personal.** Reading and
profiling a file is expensive and the result is the same for anyone, so it goes in the cache.
Which dataset is open, which columns are skipped and which tab is selected belong to one user in
one tab, so they go in the session.

## The cache (`ui/cache.py`)

### Datasets: the library

`load_dataset(dataset_id, _source, options, part)` is the only way a file becomes a dataset.
It looks the id up in a `DatasetLibrary` held by `@st.cache_resource` (`_library()`), and only
on a miss reads the file (`formats.load` + `schema.prepare_dataset`) and stores a
`LibraryEntry`.

The library is used instead of `@st.cache_data` on the loader because:

- **No copies (R-C1, R-C4).** `cache_resource` returns the same object to every caller. A
  `cache_data` hit would deserialize and copy the whole DataFrame on every rerun.
- **It can be listed and edited.** A function cache is hidden: it cannot say what it holds or
  forget one entry without all its arguments. The library offers `cached_datasets()`,
  `cached_dataset(id)`, `forget_dataset(id)` and `clear_all()`, which is what the Load page
  ("Datasets in memory") and the sidebar selector are built on.
- **It remembers the schema and the part.** Opening a dataset from memory needs its `Schema`
  and, for a table of a database, the name of the table (`LibraryEntry.label` = `file / table`).

`DatasetLibrary` is pure (`core/`), thread-safe (one lock; each session runs in its own thread)
and keeps at most `LoadConfig.cache_max_datasets` entries. `get` marks an entry as just used, so
the eviction order is "least recently used", not "oldest read".

Because the objects are shared, **nothing may modify a dataset or schema** that came from the
cache. `core/` is pure, so this holds as long as nobody calls an in-place pandas method on
`dataset.df`.

### Results: `st.cache_data`

The Profile wrappers (`base_profile`, `rows_with_missing`, `correlation`, `numeric_stats`,
`categorical_stats`, `datetime_stats`, `text_stats`, `column_overview`, `inspect_column`)
use `@st.cache_data`. They return aggregates whose size grows with the number of columns, not
of rows, so copying them on each hit is cheap (R-C1). Each has a `max_entries`
(`ProfileConfig.cache_max_datasets`, or `cache_max_columns` for the inspector) (R-C3).

The Visualization wrappers follow the same rules. `column_hints` (the columns a chart can
offer, `VisualizeConfig.cache_max_hints`) depends on the set of columns, so it takes `view_id`.
`chart_data` (`VisualizeConfig.cache_max_charts`, many small entries: R-V3) takes the id of the
whole dataset and the frozen `DataSpec`, filters included (R-V8): a chart only reads its own
columns, so skipping others does not throw its entries away.

Compare reuses `base_profile` of each whole dataset for its summary cards (the entries of
Profile with no column skipped: Compare ignores skipped columns) and adds
`compare_columns(id_a, id_b, _a, _b, names)` (`CompareConfig.cache_max_pairs`): measures of
single columns, so it takes the ids of the whole datasets. The order of the ids is part of the
key (A is the reference): a swap is another entry, but a cheap one. `_a` and `_b` are the sides
(`cache.compare_side`): each dataset with what is measured of it alone, its numeric table (the
entry of Profile) and the samples and counts of its columns (`compare.KeptColumns`, held by
`st.cache_resource`, one per dataset, at most `CompareConfig.kept_columns` columns), so comparing
a dataset with a third one measures only the third. The detail of one column is
`compare_column(id_a, id_b, _a, _b, name)` (`CompareConfig.cache_max_columns`), computed when the
column is opened.

Cleaning keeps one `Cleaner` per dataset (`cache.cleaner`, `st.cache_resource`,
`CleanConfig.max_cleaners`): not its results but the object that makes them, with the checkpoints
that let a changed decision run only what comes after it. The saved reports
(`CleanConfig.max_reports`) are another shared resource.

What sessions share (the library, the sides of Compare, the cleaners, the reports) is shared on
purpose: the same content gives the same result to everyone. The only thing one user can do to
another through it is to drop a dataset from memory, see *Emptying it*.

Conventions (details in `docs/data-loading.md` → *Caching*):

- `dataset_id` comes first and is the real key. The data goes as `_df` / `_source` / `_unparsed`
  and is not hashed (R-C2). Never pass a `dataset_id` that does not match the data.
- Other arguments are hashable: frozen dataclasses and tuples.
- Measures of single columns take the id of the whole dataset and the columns as `names`. Only
  what depends on the set of columns takes `view_id(dataset_id, skipped)`.
- Exceptions are not cached. A `ReadError` is remembered in the session instead
  (`state.set_read_error`), so a broken file is not read again on every rerun.

### Ids

| Id | Computed by | Identifies | Used as |
|---|---|---|---|
| `dataset_id` | `compute_dataset_id(bytes, options)` | Content + read options | Key of the library and of every cache wrapper |
| `view_id` | `cache.view_id(dataset_id, skipped)` | Dataset without some columns | Key of `base_profile` / `rows_with_missing` |
| `source_id` / `read_id` | Uploader `file_id` (+ `/part`) | One upload (one table of it) | Session only: "was this read already processed?" |

`dataset_id` depends only on the content, so the same file uploaded in two tabs, by two users,
or after a reload is the same entry: it is read once.

### Emptying it

| Action | Library | Sides of Compare, cleaner | `cache_data` | Sessions using that dataset |
|---|---|---|---|---|
| A sixth dataset is read | Least recently used dropped | Untouched (own LRU) | Untouched (own LRU) | Keep it open (see below) |
| "Remove" in Load → Datasets in memory (`forget_dataset`) | That entry dropped | Those of the dataset dropped | Untouched until pushed out | This session: `state.clear_dataset()`. Others keep it open |
| "Clear cache" (`clear_all`) | Emptied | Emptied (the saved reports stay) | Emptied | This session: no dataset. Others keep it open |
| Server restart | Gone | Gone | Gone | Gone |

A session that has a dataset open holds a reference to it in `st.session_state`, so the
DataFrame stays in memory until that session switches dataset or ends, even after it left the
library. The sidebar handles that case: the active dataset is added to the selector although
it is not in the library ("dropped from memory, but still open here"). Picking a dataset that is
no longer kept shows a toast asking to upload the file again.

## The session state (`ui/state/`)

The package `ui/state/` is the only code that reads or writes `st.session_state`. Each key is
declared once, as a `Slot(key, default, per_dataset=...)`, in the module of its subject
(`source`, `dataset`, `charts`, `compare`, `clean`, `widgets`), with typed accessors. The app
only uses the package (`state.get_dataset()`). `init_state()` runs on every rerun from `app.py`
and fills only the missing keys; `per_dataset` slots go back to their default when the active
dataset changes.

The keys of the dataset, the charts and Compare (those of Cleaning are described where they are
declared, `ui/state/clean.py`):

| Key | Content | Default |
|---|---|---|
| `dataset` | Active `LoadedDataset` (a reference to the library's object) | `None` |
| `dataset_id` | Its `dataset_id` | `None` |
| `upload_id` | Last upload of the Load page processed (`file_id`) | `None` |
| `source_id` | Last read processed (`read_id`) | `None` |
| `read_error` | Reads that failed: read id -> message | `{}` |
| `multipart` | File with several datasets (`library.MultipartFile`), its bytes included | `None` |
| `part` | Dataset of that file picked by the user | `None` (the first) |
| `schema` | `Schema` of the active dataset | `None` |
| `skipped_columns` | Columns left out of Profile and Visualization | `()` |
| `w_*` | Widgets whose options depend on the columns (`state.widget_key`) | — |
| `widget_prefs` | Last value of the remembered widgets (`kept_widget`), by key; `w_*` ones cleared with the dataset | `{}` |
| `chart_config_uploads` | Chart configurations loaded in Visualization (part of its uploader key) | `0` |
| `chart_config_messages` | What the last configuration load said, shown once | `()` |
| `chart_filters` | Ids of the row filter cards of Visualization, in order; each names the widgets `w_viz_filter_<id>_column` / `_value`. Cleared with the dataset | `()` |
| `dataset_switcher` | Sidebar selector of datasets | Set to `dataset_id` before each draw |
| `part_switcher` | Sidebar selector of tables | Set to the active part before each draw |
| `compare_with` | Id of the dataset in memory Compare compares the active one with (B). Kept when the active dataset changes | `None` |
| `compare_swapped` | Compare takes B as the reference. Back to `False` when A or B changes (`per_dataset`, `set_compare_with`) | `False` |
| `compare_with_selector` | Compare's selector of B | Set to `compare_with` before each draw |
| `w_compare_column` | Column open in the detail of Compare. A `w_` key: cleared with the dataset; a column that is not common to the pair falls back to the most changed one | `None` |
| `w_compare_view`, `w_compare_filter`, `w_compare_chart` | Compare's panel view (List / Matrix), its filter (all / changed / same) and the chart of the detail, remembered with `kept_widget` (the chart stays when another column is opened) | `List`, `all`, `Distribution` |

### Changing the active dataset

There are three ways in, and all of them clear the dependent state (`schema`,
`skipped_columns`, every other `per_dataset` slot and every `w_*` widget) through
`reset_slots()` and `forget_dataset_widgets()`:

| Function | Called from | Reads a file? | `source_id` |
|---|---|---|---|
| `set_dataset(dataset, id, source_id)` | `reading.read` (upload, table picked) | Yes (or a cache hit) | Set to the read |
| `switch_dataset(dataset, id, schema)` | `reading.open_kept` (sidebar selector, Load → "Open") | No: taken from the library | Kept (a table: set to its read, its file reopened) |
| `clear_dataset()` | Load → "Remove" / "Clear cache" | No | Kept |

`set_dataset` and `switch_dataset` do nothing beyond `source_id` when the id is already the
active one, so uploading the same file again keeps the schema, the skipped columns and the
widget choices. `switch_dataset` and `clear_dataset` keep `source_id` so the table picked is
not read again over the dataset the user just picked; the file still in the uploader has its
own marker (`upload_id`), so it is not read again either.

### Widgets

- A widget whose options are columns uses `key=state.widget_key("name")` (prefix `w_`), so it is
  deleted when the dataset changes and never points at a column that no longer exists.
- The two sidebar selectors are not `w_` widgets: they list datasets, not columns. Their value
  is overwritten before each draw (`sync_switcher`, `sync_part_switcher`), because the active
  dataset can also change from the Load page.
- Values are changed from `on_change` / `on_click` callbacks, never after the widget was drawn
  in the same rerun.
- Streamlit deletes the state of a widget that is not drawn in a rerun (another chart kind,
  another page). Widgets that must come back as they were are drawn with
  `state.kept_widget(st.toggle, "Label", key=..., default=...)`, which stores their value in
  `widget_prefs` and restores it before the next draw. `fits=` says whether a remembered value
  can still be drawn (a selector whose options changed); if not, the default takes its place.
  `restore_widget`, `settle_widget` and `remember_widget`
  do the same around a widget drawn by hand, `put_widget` sets one from a callback (Reset,
  a loaded configuration) and `forget_widgets` sends them back to their defaults. Visualization
  uses them for every editor option, so the options of a chart kind survive drawing another.

### Order of a rerun (`app.py`)

1. `state.init_state()`: missing keys get their defaults.
2. `reading.read_chosen_part()`: if a table was picked in the sidebar, read it now, so the page
   drawn in this rerun already shows it.
3. `nav.run()`: the page. The Load page may read an upload here.
4. `sidebar.draw()`: after the page, so a dataset read in step 3 is already listed.

## Persistence across page reloads

Reloading the page (F5, opening the URL again, a new tab) starts a **new Streamlit session**.
`st.session_state` belongs to the old one, so the new session starts with the default of
every slot. The cache lives in the server process, so it is still there.

### What is kept and what is lost

| After a reload | Kept? | Why |
|---|---|---|
| Datasets read (library) | **Yes** | `st.cache_resource`, process-wide |
| Profile and chart results | **Yes** | `st.cache_data`, process-wide; opening the dataset again is a cache hit |
| Current page | Yes | It is in the URL (`url_path` of `st.Page`: `/profile`, `/load`...) |
| Active dataset (`dataset`, `dataset_id`) | **No** | Session state |
| Schema | No, but it comes back | Stored in the `LibraryEntry`; restored by `switch_dataset` |
| Skipped columns, open tab, selected method, chart options, other `w_*` widgets | No | Session state; they start from their defaults |
| File in the uploader | No | The browser forgets it |
| File with several datasets (`multipart`, its bytes, `part`) | No, but it comes back | Its tables read are still in the library (`file / table`) with the file (`LibraryEntry.file`, up to `LoadConfig.keep_file_max_mb`): opening one reopens the file and its table selector |
| Remembered read error | No | The file is no longer in the uploader anyway |

So after a reload the user lands on the same page with no active dataset (the Profile page
shows its "Load a file" message), and the sidebar selector lists every dataset in memory with
the placeholder "Choose a dataset". One pick restores it: `switch_dataset` takes the dataset
and schema from the library without reading any file, and the Profile is served from the
cache. The same works from Load → "Datasets in memory" → "Open".

### Why the active dataset is not persisted

The active dataset is deliberately **not** saved anywhere that outlives the session (no
`st.query_params`, cookie or browser storage). It can be reached again with one click from the
dataset selector of the sidebar, which every page shows while the cache holds a dataset, so
restoring it automatically would save one click and cost:

- **Stale ids.** The id would point at a library that changes under it: the dataset may have
  been pushed out (LRU), removed, or cleared by another session, or the server may have
  restarted. Every restore would need a fallback path and a message for "that dataset is gone",
  which the selector already handles in one place.
- **Shared library, personal choice.** The library is shared by every session, so "the last
  dataset" is not a per-user fact. Picking it from the list makes the choice explicit.
- **Partial restores.** Restoring only the dataset would bring back a Profile without the
  skipped columns and widget choices the user had, which is more confusing than starting clean.
  Persisting all of that would mean a second copy of the state with its own rules.
- **Simplicity.** `ui/state/` keeps one rule: the session state lives as long as the session.

If this changes (for example to restore the dataset from the URL), the restore must go through
`cache.cached_dataset(id)` + `state.switch_dataset`, treat a missing entry as "no dataset", and
run before the page draws (next to `reading.read_chosen_part()` in `app.py`).

### Server restart

Everything is lost: the cache is in memory only, nothing is written to disk. The user uploads
the file again; `compute_dataset_id` gives the same id as before.

## Adding state or a cache entry

- **New session key:** a `Slot` in the module of `ui/state/` of its subject, with `per_dataset=True`
  if it must go with the dataset, and typed accessors, exported by the package. If it is a
  widget that depends on the columns, prefer a `w_` widget key.
- **New cached computation:** a wrapper in `ui/cache.py` that calls one core function, with
  `dataset_id` first, the data as `_df`, hashable arguments, a `max_entries` and an aggregate as
  result (R-C1 to R-C6). Pick `dataset_id` or `view_id` by whether it depends on the set of
  columns.
- **Something that must survive a reload** belongs in the cache, keyed by content, not in the
  session. Ask whether it is really shared by every user first.
