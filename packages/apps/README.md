# packages/apps — obrian applications

Desktop client for running brain foundation models — the Ollama experience for
EEG, MEG, iEEG, fMRI and fNIRS.

## Platforms

| Path                        | App                   | Status |
| --------------------------- | --------------------- | ------ |
| [`desktop/qt`](desktop/qt/) | Qt/C++ desktop client | active |

Future platforms slot in as sibling directories — `apps/mobile/…`,
`apps/desktop/<toolkit>/` — without touching shared logic.

## Conventions

- Shared logic lives outside the apps layer — clients are thin shells that wire
  UI events to it, never reimplement domain behavior.
- Desktop packaging artifacts (`.app` bundles, DMGs, installers) are built
  per-app and published through the repo's release automation.
- Branding comes from the canonical sources in
  [`assets/branding/`](../../../assets/branding/) — never hand-edit generated
  icons or hand-draw replacements.
- No telemetry or analytics in any client.

## See also

- [`docs/04-architecture.md`](../../../docs/04-architecture.md) — how apps,
  shared logic and the landing site fit together
- [`packages/landing/`](../landing/) — the product landing site
