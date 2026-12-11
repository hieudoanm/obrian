# AGENTS.md — assets

Canonical branding for obrian.

## Layout

- `branding/svg/*.svg` — canonical logo/favicon sources; `branding/png/` is generated output, never edit PNGs directly.
- `svg-to-png.sh` — renders `*/svg/*` → `*/png/*` (requires `rsvg-convert`).
- `sync-assets.sh` — publishes branding into `packages/landing/public/`.

## Commands

```bash
assets/svg-to-png.sh     # after editing any SVG
assets/sync-assets.sh    # after editing branding SVGs
```

## Conventions

- The brand mark is the **`RiBrain4Line` glyph from `react-icons/ri`** — the same icon set the landing page uses — a dark `#0A0A0A` glyph centered on a white background. `favicon.svg` uses a fully rounded (circle) background with the glyph at ~3/4 height (`translate(28 28) scale(19)`); `logo.svg` is a full-bleed white square (`rect` with no `rx`) with the glyph at full height (`translate(-32 -32) scale(24)`).
- `favicon.ico` is rendered by `sync-assets.sh` via `rsvg-convert` + `magick` when both are installed; otherwise `favicon.svg` is the fallback.
- `og.svg` is the 1200×630 social card — `sync-assets.sh` renders it to `public/og.png`, referenced by the landing's OpenGraph/Twitter metadata.

## Validation

- Re-run `sync-assets.sh` after SVG edits and confirm `packages/landing/public/{logo,favicon}.svg` (+ `favicon.ico`) refresh.
