# 00 — Overview

Product vision and scope for `obrian` (`obrian`).

- **What it is:** a local runtime for brain foundation models — a model registry
  (YAML manifests), a pull/run lifecycle, per-model adapters that wrap each
  model's original implementation, a `obrian` CLI, a local FastAPI server and a
  Python SDK — plus a static landing site.
- **Why it exists:** running a brain foundation model today means cloning repos,
  resolving bespoke dependencies and writing custom checkpoint code. `obrian`
  gives one consistent interface: discover → pull → run → serve.
- **Surfaces:** `packages/libs/obrian` (`obrian` package, `obrian` binary),
  `packages/landing` (Next.js site → GitHub Pages), `packages/apps/cross/qt`
  (OBrian Desktop — native PySide6/QML app).
- **Scope boundary:** inference runtime only. Not a training framework, not an
  analysis library, not a replacement for PyTorch/MNE. Model-native execution:
  adapters wrap upstream implementations; preprocessing is explicit and
  recorded, never silent.
- **Current model set:** 120 manifests — `universal-brain-base` (Meta;
  EEG/MEG/iEEG/fMRI/fNIRS), `brainof`, `brainomni-base`, `brainlm`, `reve*`,
  `luna`, `barista-coords`, LEAF/LingSante-Pulse/OmniEEG, Guetschel2026 masking
  checkpoints, and braindecode-family EEG/iEEG models. All
  `status: experimental`.

| No.       | Model                            | Family        | Subfamily     | EEG       | MEG       | iEEG      | fMRI      | fNIRS     |
| --------- | -------------------------------- | ------------- | ------------- | --------- | --------- | --------- | --------- | --------- |
| 1         | `axon`                           | braindecode   | -             | Supported | -         | -         | -         | -         |
| 2         | `barista-coords`                 | braindecode   | barista       | -         | -         | Supported | -         | -         |
| 3         | `biot-prest`                     | braindecode   | biot          | Supported | -         | -         | -         | -         |
| 4         | `biot-shhs`                      | braindecode   | biot          | Supported | -         | -         | -         | -         |
| 5         | `biot-six-datasets`              | braindecode   | biot          | Supported | -         | -         | -         | -         |
| 6         | `brainomni-base`                 | braindecode   | brainomni     | Supported | -         | -         | -         | -         |
| 7         | `brainomni-tiny`                 | braindecode   | brainomni     | Supported | -         | -         | -         | -         |
| 8         | `corteg-small`                   | braindecode   | corteg        | -         | -         | Supported | -         | -         |
| 9         | `corteg-stanford-pooled`         | braindecode   | corteg        | -         | -         | Supported | -         | -         |
| 10        | `diver-01s-tiny`                 | braindecode   | diver1        | -         | -         | Supported | -         | -         |
| 11        | `diver-1s-small`                 | braindecode   | diver1        | -         | -         | Supported | -         | -         |
| 12        | `eegdino-medium`                 | braindecode   | eegdino       | Supported | -         | -         | -         | -         |
| 13        | `eegdino-small`                  | braindecode   | eegdino       | Supported | -         | -         | -         | -         |
| 14        | `geonirs-base`                   | braindecode   | geonirs       | -         | -         | -         | -         | Supported |
| 15        | `geonirs-large`                  | braindecode   | geonirs       | -         | -         | -         | -         | Supported |
| 16        | `mvpformer-m-pretrained`         | braindecode   | mvpformer     | -         | -         | Supported | -         | -         |
| 17        | `mvpformer-m-swec`               | braindecode   | mvpformer     | -         | -         | Supported | -         | -         |
| 18        | `mvpformer-s`                    | braindecode   | mvpformer     | -         | -         | Supported | -         | -         |
| 19        | `mvpformer-s-fnusa`              | braindecode   | mvpformer     | -         | -         | Supported | -         | -         |
| 20        | `mvpformer-s-mayo`               | braindecode   | mvpformer     | -         | -         | Supported | -         | -         |
| 21        | `mvpformer-s-swec`               | braindecode   | mvpformer     | -         | -         | Supported | -         | -         |
| 22        | `samba-100s`                     | braindecode   | samba         | Supported | -         | -         | -         | -         |
| 23        | `samba-2s`                       | braindecode   | samba         | Supported | -         | -         | -         | -         |
| 24        | `signal-jepa`                    | braindecode   | signaljepa    | Supported | -         | -         | -         | -         |
| 25        | `signal-jepa-without-chans`      | braindecode   | signaljepa    | Supported | -         | -         | -         | -         |
| 26        | `signaljepa-contextual`          | braindecode   | signaljepa    | Supported | -         | -         | -         | -         |
| 27        | `signaljepa-postlocal`           | braindecode   | signaljepa    | Supported | -         | -         | -         | -         |
| 28        | `signaljepa-prelocal`            | braindecode   | signaljepa    | Supported | -         | -         | -         | -         |
| 29        | `signaljepa-pretrained`          | braindecode   | signaljepa    | Supported | -         | -         | -         | -         |
| 30        | `steegformer-base`               | braindecode   | steegformer   | Supported | -         | -         | -         | -         |
| 31        | `steegformer-large`              | braindecode   | steegformer   | Supported | -         | -         | -         | -         |
| 32        | `steegformer-largev2`            | braindecode   | steegformer   | Supported | -         | -         | -         | -         |
| 33        | `steegformer-small`              | braindecode   | steegformer   | Supported | -         | -         | -         | -         |
| 34        | `bbl`                            | braindecode   | -             | -         | Supported | -         | -         | -         |
| 35        | `bendr`                          | braindecode   | -             | Supported | -         | -         | -         | -         |
| 36        | `brainbert`                      | braindecode   | -             | -         | -         | Supported | -         | -         |
| 37        | `braintokenizer`                 | braindecode   | -             | Supported | -         | -         | -         | -         |
| 38        | `brant`                          | braindecode   | -             | -         | -         | Supported | -         | -         |
| 39        | `cbramod`                        | braindecode   | -             | Supported | -         | -         | -         | -         |
| 40        | `codebrain`                      | braindecode   | -             | Supported | -         | -         | -         | -         |
| 41        | `duin`                           | braindecode   | -             | -         | -         | Supported | -         | -         |
| 42        | `eegpt`                          | braindecode   | -             | Supported | -         | -         | -         | -         |
| 43        | `epint`                          | braindecode   | -             | Supported | -         | -         | -         | -         |
| 44        | `jungmae`                        | braindecode   | -             | -         | -         | -         | -         | Supported |
| 45        | `labram`                         | braindecode   | -             | Supported | -         | -         | -         | -         |
| 46        | `labram-braindecode`             | braindecode   | labram        | Supported | -         | -         | -         | -         |
| 47        | `mapa`                           | braindecode   | -             | -         | -         | Supported | -         | -         |
| 48        | `megxl`                          | braindecode   | -             | -         | Supported | -         | -         | -         |
| 49        | `mirepnet`                       | braindecode   | -             | Supported | -         | -         | -         | -         |
| 50        | `mtrenirs`                       | braindecode   | -             | -         | -         | -         | -         | Supported |
| 51        | `neurorvq`                       | braindecode   | -             | Supported | -         | -         | -         | -         |
| 52        | `pratibha2`                      | braindecode   | -             | Supported | -         | -         | -         | -         |
| 53        | `sleepfm`                        | braindecode   | -             | Supported | -         | -         | -         | -         |
| 54        | `sleepfmstager`                  | braindecode   | -             | Supported | -         | -         | -         | -         |
| 55        | `tfm-tokenizer`                  | braindecode   | tfm_tokenizer | Supported | -         | -         | -         | -         |
| 56        | `zuna`                           | braindecode   | -             | Supported | -         | -         | -         | -         |
| 57        | `brainof`                        | brainof       | -             | Supported | Supported | -         | Supported | -         |
| 58        | `brainof-large`                  | brainof       | -             | Supported | Supported | -         | Supported | -         |
| 59        | `eeg-vjepa-vit-b`                | eegvjepa      | -             | Supported | -         | -         | -         | -         |
| 60        | `eeg-vjepa-vit-m`                | eegvjepa      | -             | Supported | -         | -         | -         | -         |
| 61        | `universal-brain-base`           | facebook      | -             | Supported | Supported | Supported | Supported | Supported |
| 62        | `universal-brain-small`          | facebook      | -             | Supported | Supported | Supported | Supported | Supported |
| 63        | `universal-brain-tiny`           | facebook      | -             | Supported | Supported | Supported | Supported | Supported |
| 64        | `universal-brain-xtiny`          | facebook      | -             | Supported | Supported | Supported | Supported | Supported |
| 65        | `fbert-1m`                       | fbert         | -             | -         | -         | -         | Supported | -         |
| 66        | `fbert-8m`                       | fbert         | -             | -         | -         | -         | Supported | -         |
| 67        | `luna`                           | luna          | -             | Supported | -         | -         | -         | -         |
| 68        | `luna-huge`                      | luna          | -             | Supported | -         | -         | -         | -         |
| 69        | `luna-large`                     | luna          | -             | Supported | -         | -         | -         | -         |
| 70        | `pratibha-1-medium`              | manas1        | -             | Supported | -         | -         | -         | -         |
| 71        | `pratibha-1-small`               | manas1        | -             | Supported | -         | -         | -         | -         |
| 72        | `neuralace-codec`                | neuralace-eeg | -             | Supported | -         | -         | -         | -         |
| 73        | `neuralace-eeg`                  | neuralace-eeg | -             | Supported | -         | -         | -         | -         |
| 74        | `neuralace-eeg-raw`              | neuralace-eeg | -             | Supported | -         | -         | -         | -         |
| 75        | `neurolm-b`                      | neurolm       | -             | Supported | -         | -         | -         | -         |
| 76        | `neurolm-l`                      | neurolm       | -             | Supported | -         | -         | -         | -         |
| 77        | `neurolm-xl`                     | neurolm       | -             | Supported | -         | -         | -         | -         |
| 78        | `physiowave-t`                   | physiowave    | -             | Supported | -         | -         | -         | -         |
| 79        | `brain-jepa`                     | -             | -             | -         | -         | -         | Supported | -         |
| 80        | `braindit`                       | -             | -             | -         | -         | -         | Supported | -         |
| 81        | `braingfm`                       | -             | -             | -         | -         | -         | Supported | -         |
| 82        | `brainlm`                        | -             | -             | -         | -         | -         | Supported | -         |
| 83        | `brainpro`                       | -             | -             | Supported | -         | -         | -         | -         |
| 84        | `brainsemantoks`                 | -             | -             | -         | -         | -         | Supported | -         |
| 85        | `cortexmae`                      | -             | -             | -         | -         | -         | Supported | -         |
| 86        | `cortexmae-a424`                 | -             | -             | -         | -         | -         | Supported | -         |
| 87        | `cortexmae-schaefer1000`         | -             | -             | -         | -         | -         | Supported | -         |
| 88        | `cortexmae-schaefer400-seed2`    | -             | -             | -         | -         | -         | Supported | -         |
| 89        | `eeg-x`                          | -             | -             | Supported | -         | -         | -         | -         |
| 90        | `eeg-x-dreamer`                  | -             | -             | Supported | -         | -         | -         | -         |
| 91        | `eeg-x-stew`                     | -             | -             | Supported | -         | -         | -         | -         |
| 92        | `eeg-x-tuev`                     | -             | -             | Supported | -         | -         | -         | -         |
| 93        | `eegmamba`                       | -             | -             | Supported | -         | -         | -         | -         |
| 94        | `fmri-lm`                        | -             | -             | -         | -         | -         | Supported | -         |
| 95        | `labram-at-scale-atom-base`      | -             | -             | Supported | -         | -         | -         | -         |
| 96        | `legend`                         | -             | -             | Supported | -         | -         | -         | -         |
| 97        | `mantis-8m`                      | -             | -             | Supported | -         | -         | -         | -         |
| 98        | `meggpt`                         | -             | -             | -         | Supported | -         | -         | -         |
| 99        | `mendr`                          | -             | -             | Supported | -         | Supported | -         | -         |
| 100       | `neuro-gpt`                      | -             | -             | Supported | -         | -         | -         | -         |
| 101       | `neurostorm`                     | -             | -             | -         | -         | -         | Supported | -         |
| 102       | `omnifmri`                       | -             | -             | -         | -         | -         | Supported | -         |
| 103       | `panluna`                        | -             | -             | Supported | -         | -         | -         | -         |
| 104       | `popt`                           | -             | -             | -         | -         | Supported | -         | -         |
| 105       | `reve`                           | -             | -             | Supported | -         | -         | -         | -         |
| 106       | `reve-large`                     | -             | -             | Supported | -         | -         | -         | -         |
| 107       | `reve-small`                     | -             | -             | Supported | -         | -         | -         | -         |
| 108       | `singlem`                        | -             | -             | Supported | -         | -         | -         | -         |
| 109       | `spera-eeg`                      | -             | -             | Supported | -         | -         | -         | -         |
| 110       | `spotr`                          | -             | -             | Supported | -         | Supported | -         | -         |
| 111       | `leaf`                           | -             | -             | Supported | -         | -         | -         | -         |
| 112       | `lingsante-pulse`                | -             | -             | Supported | -         | -         | -         | -         |
| 113       | `omni-eeg`                       | -             | -             | Supported | -         | -         | -         | -         |
| 114       | `eeg-fm-masking-mae-r9cm-l2`     | braindecode   | guetschel2026 | Supported | -         | -         | -         | -         |
| 115       | `eeg-fm-masking-jepa-r9cm-l2`    | braindecode   | guetschel2026 | Supported | -         | -         | -         | -         |
| 116       | `eeg-fm-masking-mae-r6cm-l2`     | braindecode   | guetschel2026 | Supported | -         | -         | -         | -         |
| 117       | `eeg-fm-masking-jepa-r6cm-l2`    | braindecode   | guetschel2026 | Supported | -         | -         | -         | -         |
| 118       | `eeg-fm-masking-mae-r12cm-l2`    | braindecode   | guetschel2026 | Supported | -         | -         | -         | -         |
| 119       | `eeg-fm-masking-jepa-r12cm-l2`   | braindecode   | guetschel2026 | Supported | -         | -         | -         | -         |
| 120       | `eeg-fm-masking-mae-r9cm-l4`     | braindecode   | guetschel2026 | Supported | -         | -         | -         | -         |
| 121       | `labram-at-scale-atom-large`     | -             | -             | Supported | -         | -         | -         | -         |
| 122       | `labram-at-scale-atom-huge`      | -             | -             | Supported | -         | -         | -         | -         |
| 123       | `labram-at-scale-molecule-base`  | -             | -             | Supported | -         | -         | -         | -         |
| 124       | `labram-at-scale-molecule-large` | -             | -             | Supported | -         | -         | -         | -         |
| 125       | `labram-at-scale-molecule-huge`  | -             | -             | Supported | -         | -         | -         | -         |
| 126       | `labram-at-scale-quark-base`     | -             | -             | Supported | -         | -         | -         | -         |
| 127       | `labram-at-scale-quark-large`    | -             | -             | Supported | -         | -         | -         | -         |
| 128       | `labram-at-scale-quark-huge`     | -             | -             | Supported | -         | -         | -         | -         |
| 129       | `labram-at-scale-quark-giant`    | -             | -             | Supported | -         | -         | -         | -         |
| 130       | `hear-base`                      | -             | -             | Supported | -         | -         | -         | -         |
| 131       | `hear-large`                     | -             | -             | Supported | -         | -         | -         | -         |
| 132       | `brainmass`                      | -             | -             | -         | -         | -         | Supported | -         |
| 133       | `braincodes`                     | -             | -             | Supported | -         | -         | -         | -         |
| 134       | `brainsymphony`                  | -             | -             | -         | -         | -         | Supported | -         |
| 135       | `swift`                          | -             | -             | -         | -         | -         | Supported | -         |
| 136       | `neuromamba-small`               | -             | -             | -         | -         | -         | Supported | -         |
| 137       | `neuromamba-base`                | -             | -             | -         | -         | -         | Supported | -         |
| 138       | `neuromamba-medium`              | -             | -             | -         | -         | -         | Supported | -         |
| 139       | `brainlm-650m`                   | -             | -             | -         | -         | -         | Supported | -         |
| 140       | `denolem`                        | -             | -             | Supported | -         | -         | -         | -         |
| 141       | `mind-eeg-tiny`                  | -             | -             | Supported | -         | -         | -         | -         |
| 142       | `mind-eeg-small`                 | -             | -             | Supported | -         | -         | -         | -         |
| 143       | `mind-eeg-base`                  | -             | -             | Supported | -         | -         | -         | -         |
| 144       | `mind-eeg-large`                 | -             | -             | Supported | -         | -         | -         | -         |
| 145       | `mnemodyn-orion-333`             | -             | -             | -         | -         | -         | Supported | -         |
| 146       | `mnemodyn-orion-424`             | -             | -             | -         | -         | -         | Supported | -         |
| 147       | `mnemodyn-orion-450`             | -             | -             | -         | -         | -         | Supported | -         |
| 148       | `mnemodyn-orion-450-ukbiobank`   | -             | -             | -         | -         | -         | Supported | -         |
| 149       | `eegdm`                          | -             | -             | Supported | -         | -         | -         | -         |
| 150       | `lead`                           | -             | -             | Supported | -         | -         | -         | -         |
| 151       | `brainharmony`                   | -             | -             | -         | -         | -         | Supported | -         |
| 152       | `lumamba-lejepa-128`             | -             | -             | Supported | -         | -         | -         | -         |
| 153       | `lumamba-lejepa-300`             | -             | -             | Supported | -         | -         | -         | -         |
| 154       | `scerebro`                       | -             | -             | Supported | -         | -         | -         | -         |
| 155       | `tablet`                         | -             | -             | -         | -         | -         | Supported | -         |
| **Total** | **155 models**                   | -             | -             | **105**   | **9**     | **22**    | **33**    | **8**     |
