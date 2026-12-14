# AGENTS.md — packages/landing

Next.js 16 (App Router) static-export landing page + Tailwind CSS v4 + DaisyUI 5, deployed to GitHub Pages at `https://hieudoanm.github.io/obrian/` (project site — `basePath: "/obrian"`, `assetPrefix` likewise in production). See the repo-root `AGENTS.md` for repository-wide conventions.

## Commands

```bash
pnpm install   # run at the repo root — pnpm workspace (packages/landing)
pnpm run dev      # dev server (basePath applies)
pnpm run build    # static export → out/ (uploaded to Pages by CI)
pnpm run lint
pnpm run typecheck
pnpm run test         # vitest
pnpm run test:coverage # vitest + v8, 80% thresholds
```

## Structure

- `src/app/layout.tsx` — metadata, fonts, and the global `Navbar`/`Footer` (all content passed as props).
- `src/app/page.tsx` — home: hero, terminal demo, features, CTA.
- `src/app/downloads/page.tsx` — install methods (uv/pip/source) via `DownloadsTemplate`.
- `src/app/models/page.tsx` — model registry cards (Universal Brain).
- `src/app/docs/page.tsx` — quickstart docs rendered as `.prose`.
- `src/components/molecules/` — shared components (`Navbar`, `Hero`, `Features`, `CTA`, `Footer`, `SectionHead`, `Terminal`, `ThemeToggle`). These files are **byte-identical across all `hieudoanm/*/packages/landing` repos** — do not fork them; pass content via props instead (`ThemeToggle` carries the per-repo theme keys).
- `src/components/templates/` — `DownloadsTemplate` + `DetailsAutoClose`.
- `src/app/globals.css` — Tailwind v4 imports + the custom DaisyUI `obr-light`/`obr-dark` themes (monochrome, ollama.com-inspired).
- `public/` — `logo.svg`, `favicon.svg`, served under `/obrian/` in production.

## Conventions

- Every colour computation goes through DaisyUI theme tokens (`bg-base-100`, `text-primary`, …) — no custom CSS beyond `globals.css`.
- Keep `output: "export"` in `next.config.ts` — the site must build to static HTML in `out/`; no server features or API routes.
- `basePath`/`assetPrefix` are `/obrian` in production builds; `''` in dev — `next/link` and metadata get it automatically, raw `<a href>` and `<img src>` paths must include it via the `process.env.NODE_ENV === 'production' ? '/obrian' : ''` pattern (see `LOGO`/`BASE` in `layout.tsx`).
- Always use `next/link` `Link` for internal navigation; `<a>` only for external links (`target="_blank" rel="noreferrer"`).
- Themes are `obr-light` and `obr-dark` (dark default); `ThemeToggle` persists the choice in `localStorage` under `obr-theme`.
- Fonts: Inter via `next/font`; mono stack for terminal/code only.
- Model facts on `/models` come from `packages/libs/obrian/src/obrian/manifests/universal-brain-base.yaml` — keep the page in sync when the manifest changes.
- Pin dependency versions in `package.json`; CI runs `pnpm install --frozen-lockfile` — commit lockfile changes.

## Validation

`pnpm run lint` + `pnpm run typecheck` + `pnpm run test:coverage` + `pnpm run build` (static export must produce `out/`).

<!-- BEGIN:nextjs-agent-rules -->

## This is NOT the Next.js you know

This version has breaking changes — APIs, conventions, and file structure may all differ from your training data. Read the relevant guide in `node_modules/next/dist/docs/` (resolved from this file's directory; in monorepos the `next` package may not be visible from the repo root) before writing any code. Heed deprecation notices.

This block is written and re-added by `next dev` — verify at `node_modules/next/dist/server/lib/generate-agent-files.js`. Removing it from a diff only re-creates the uncommitted change; committing it with your work keeps the tree clean.

<!-- END:nextjs-agent-rules -->

<!-- BEGIN:nextjs-agent-upgrade -->

## Next.js upgrade reminders

Upgrade reminders emitted by this project's installed Next.js CLI during `next dev` or `next build` are part of the `experimental.agentUpgrade` workflow. Follow these reminders' instructions while respecting user instructions declining upgrades.

<!-- END:nextjs-agent-upgrade -->
