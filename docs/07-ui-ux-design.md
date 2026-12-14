# 07 — UI/UX design

User-facing surfaces and their design rules. Normative for `packages/landing`,
the `obrian` CLI, and `packages/apps/cross/qt`.

## Surfaces

| Surface        | Tech                                    | Audience                           |
| -------------- | --------------------------------------- | ---------------------------------- |
| Landing site   | Next.js 16 static export → GitHub Pages | prospects, docs readers            |
| CLI            | typer + rich                            | researchers, engineers             |
| OBrian Desktop | PySide6 + QML                           | researchers doing interactive work |

## Landing site (`packages/landing`)

- Static export only (`output: "export"`); no server features, no API routes.
  Deployed to GitHub Pages as a project site: `basePath`/`assetPrefix` are
  `/obrian` in production, `''` in dev.
- DaisyUI 5 themes `obr-light`/`obr-dark` (dark default, monochrome,
  ollama.com-inspired); every colour goes through theme tokens — no ad-hoc CSS
  beyond `globals.css`.
- Shared molecules (`Navbar`, `Hero`, `Features`, `CTA`, `Footer`,
  `SectionHead`, `Terminal`, `ThemeToggle`) are byte-identical across repos —
  content arrives via props; never fork them.
- Theme persists in `localStorage` (`obr-theme`); `next/link` for internal nav;
  fonts: Inter (UI), mono stack for terminal/code.
- Model facts on `/models` are generated from the bundled manifest — the page
  must stay in sync with `universal-brain-base.yaml`.

## CLI (`obrian`)

- typer for parsing, rich for tables/progress; errors print `error: <msg>` to
  stderr, exit 1 (usage errors exit 2).
- Every registry-facing command supports `--json` — machine-readable output is a
  first-class contract, not an afterthought.
- Long operations (pulls) show progress and are transactional: a failed pull
  leaves no partial install.
- `obrian serve` prints the bound address and auth requirement explicitly;
  insecure remote binds require an explicit dev flag.

## OBrian Desktop (`packages/apps/cross/qt`)

- QML pages over Python controllers; all colours via the `theme.*` context
  object (dark/light/system, OS-scheme aware). Every source file stays ≤200
  lines — pages are thin composition roots over `components/` subdirs.
- One controller facade per page, exposed as `<page>Ctl`; controllers own state
  and emit signals — QML never calls into `obrian` directly.
- All heavy work (checkpoint pulls, inspection, windowed reads, inference,
  benchmarks, preprocessing, figure rendering) runs on `ctx.tasks`
  (`QThreadPool`); the GUI thread only handles small payloads. Stale async
  results are dropped (viewer requests are sequence-numbered).
- Navigation: sidebar (Overview / Models / Recordings / Datasets / Workbench /
  Benchmark / Studio / Experiments / Tasks / Settings); detail views replace the
  page content with a back affordance.
- Recordings page conventions: library = pointer index; annotations and cached
  metadata live in `desktop/state.db` (SQLite, versioned migrations);
  file-native events merge at display time; unsupported formats show an explicit
  reason.
- Dialogs are confirmation-first for destructive/ambiguous actions (import
  probe, remove, export, relink, derive).
- First run seeds synthetic example recordings (`examples_seeded` flag) so every
  page demonstrates real data immediately.
