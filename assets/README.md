# assets/

Canonical branding for **obrian** — the omni runtime for open brain foundation models.

## Layout

```
assets/
├── AGENTS.md                  # conventions for agents working here
├── README.md                  # this file
├── svg-to-png.sh              # render branding/svg/*.svg → branding/png/*.png
├── sync-assets.sh             # publish branding into packages/landing/public/
└── branding/
    ├── svg/                   # canonical sources — edit these
    │   ├── logo.svg           # app logo (512×512)
    │   ├── favicon.svg        # browser favicon mark
    │   └── og.svg             # 1200×630 social share card
    └── png/                   # generated output — never edit by hand
        ├── logo.png
        ├── favicon.png
        └── og.png
```

## The brand mark

The mark is the **`RiBrain4Line` glyph from `react-icons/ri`** — the same icon set the landing page uses — rendered dark (`#0A0A0A`) on white:

- `favicon.svg` — fully rounded (circle) background, glyph at ~3/4 height (`translate(28 28) scale(19)` on a 512 viewBox).
- `logo.svg` — full-bleed white square (`rect` with `rx="96"`), glyph at full height (`translate(28 28) scale(19)`).
- `og.svg` — 1200×630 social card: glyph in the left column (`translate(110 135) scale(15)`), **OBrian** wordmark + tagline in the right column starting at `x=540` (the glyph ends at `x=440`, keeping a 100 px gutter), modalities footer bottom-right.

All text uses `Inter, Arial, Helvetica, sans-serif`; keep the wordmark as **OBrian** (the project was renamed from OpenBrainRuntime — do not reintroduce the old name).

## Regenerating outputs

Requires `rsvg-convert` (`brew install librsvg`) and, for `favicon.ico`, ImageMagick (`brew install imagemagick`).

```bash
assets/svg-to-png.sh    # re-render branding/png/*.png from the SVGs
assets/sync-assets.sh   # copy SVGs/PNGs into packages/landing/public/
                        # and render public/og.png + public/favicon.ico
```

`sync-assets.sh` publishes:

| source | destination |
| --- | --- |
| `branding/svg/logo.svg` | `packages/landing/public/logo.svg` |
| `branding/svg/favicon.svg` | `packages/landing/public/favicon.svg` |
| `branding/png/logo.png` | `packages/landing/public/logo.png` |
| `branding/svg/og.svg` | `packages/landing/public/og.png` (1200×630) |
| `public/favicon.svg` | `packages/landing/public/favicon.ico` (multi-size) |

The landing's OpenGraph/Twitter metadata references `public/og.png`.

## Rules

- **SVGs are canonical.** Never edit files in `branding/png/` or `packages/landing/public/` directly — edit the SVG and re-run the scripts above.
- Keep the glyph path byte-identical across `logo.svg`, `favicon.svg`, and `og.svg` — it is the same `RiBrain4Line` path, only the transform changes.
- `favicon.ico` is a generated fallback; browsers use `favicon.svg`.
