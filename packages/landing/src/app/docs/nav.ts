export interface DocsNavItem {
  href: string;
  label: string;
}

export interface DocsNavGroup {
  group: string;
  items: DocsNavItem[];
}

export const DOCS_NAV: DocsNavGroup[] = [
  {
    group: 'Get started',
    items: [
      { href: '/docs/', label: 'Overview' },
      { href: '/docs/guides/quickstart/', label: 'Quickstart' },
    ],
  },
  {
    group: 'Interfaces',
    items: [
      { href: '/docs/interfaces/cli/', label: 'CLI reference' },
      { href: '/docs/interfaces/sdk/', label: 'Python SDK' },
      { href: '/docs/interfaces/benchmark/', label: 'Benchmark Lab' },
      { href: '/docs/interfaces/api/', label: 'REST API' },
    ],
  },
  {
    group: 'Reference',
    items: [
      { href: '/docs/reference/models/', label: 'Models & adapters' },
      { href: '/docs/reference/formats/', label: 'Recording formats' },
      { href: '/docs/reference/provenance/', label: 'Provenance' },
      { href: '/docs/reference/config/', label: 'Configuration' },
      { href: '/docs/reference/errors/', label: 'Errors' },
    ],
  },
  {
    group: 'Examples',
    items: [
      { href: '/docs/examples/models/', label: 'All models' },
      { href: '/docs/examples/bbl/', label: 'BBL' },
      { href: '/docs/examples/bendr/', label: 'BENDR' },
      { href: '/docs/examples/biot-prest/', label: 'BIOT-PREST' },
      { href: '/docs/examples/biot-shhs/', label: 'BIOT-SHHS' },
      {
        href: '/docs/examples/biot-six-datasets/',
        label: 'BIOT Six-Datasets',
      },
      { href: '/docs/examples/brainbert/', label: 'BrainBERT' },
      { href: '/docs/examples/brainlm/', label: 'BrainLM' },
      { href: '/docs/examples/brainof/', label: 'Brain-OF' },
      { href: '/docs/examples/brainomni-base/', label: 'BrainOmni Base' },
      { href: '/docs/examples/brainomni-tiny/', label: 'BrainOmni Tiny' },
      { href: '/docs/examples/braintokenizer/', label: 'BrainTokenizer' },
      { href: '/docs/examples/brant/', label: 'Brant' },
      { href: '/docs/examples/cbramod/', label: 'CBraMod' },
      { href: '/docs/examples/codebrain/', label: 'CodeBrain' },
      { href: '/docs/examples/corteg-small/', label: 'CORTEG-Small' },
      {
        href: '/docs/examples/corteg-stanford-pooled/',
        label: 'CORTEG Stanford Pooled',
      },
      { href: '/docs/examples/diver-01s-tiny/', label: 'DIVER-1 0.1s Tiny' },
      { href: '/docs/examples/diver-1s-small/', label: 'DIVER-1 1s Small' },
      { href: '/docs/examples/duin/', label: 'DuIN' },
      { href: '/docs/examples/eegdino-medium/', label: 'EEG-DINO Medium' },
      { href: '/docs/examples/eegdino-small/', label: 'EEG-DINO Small' },
      { href: '/docs/examples/eegpt/', label: 'EEGPT' },
      { href: '/docs/examples/epint/', label: 'EpiNT' },
      { href: '/docs/examples/geonirs-base/', label: 'GeoNIRS-Base' },
      { href: '/docs/examples/geonirs-large/', label: 'GeoNIRS-Large' },
      { href: '/docs/examples/jungmae/', label: 'JungMAE' },
      { href: '/docs/examples/labram/', label: 'LaBraM' },
      { href: '/docs/examples/luna/', label: 'LUNA' },
      { href: '/docs/examples/mapa/', label: 'MAPA' },
      { href: '/docs/examples/megxl/', label: 'MEGXL' },
      { href: '/docs/examples/mirepnet/', label: 'MIRepNet' },
      { href: '/docs/examples/mtrenirs/', label: 'MtReNIRS' },
      {
        href: '/docs/examples/mvpformer-m-pretrained/',
        label: 'MVPFormer-M',
      },
      { href: '/docs/examples/mvpformer-m-swec/', label: 'MVPFormer-M-SWEC' },
      { href: '/docs/examples/mvpformer-s/', label: 'MVPFormer-S' },
      { href: '/docs/examples/mvpformer-s-fnusa/', label: 'MVPFormer-S-FNUSE' },
      { href: '/docs/examples/mvpformer-s-mayo/', label: 'MVPFormer-S-MAYO' },
      { href: '/docs/examples/mvpformer-s-swec/', label: 'MVPFormer-S-SWEC' },
      { href: '/docs/examples/neurorvq/', label: 'NeuroRVQ' },
      { href: '/docs/examples/pratibha2/', label: 'Pratibha2' },
      { href: '/docs/examples/reve/', label: 'REVE' },
      { href: '/docs/examples/samba-100s/', label: 'SAMBA-100s' },
      { href: '/docs/examples/samba-2s/', label: 'SAMBA-2s' },
      { href: '/docs/examples/signal-jepa/', label: 'Signal-JEPA 62-ch' },
      {
        href: '/docs/examples/signal-jepa-without-chans/',
        label: 'Signal-JEPA No-Chans',
      },
      {
        href: '/docs/examples/signaljepa-contextual/',
        label: 'Signal-JEPA Contextual',
      },
      {
        href: '/docs/examples/signaljepa-postlocal/',
        label: 'Signal-JEPA PostLocal',
      },
      {
        href: '/docs/examples/signaljepa-prelocal/',
        label: 'Signal-JEPA PreLocal',
      },
      {
        href: '/docs/examples/signaljepa-pretrained/',
        label: 'Signal-JEPA Pretrained',
      },
      { href: '/docs/examples/sleepfm/', label: 'SleepFM' },
      { href: '/docs/examples/sleepfmstager/', label: 'SleepFM Stager' },
      { href: '/docs/examples/steegformer-base/', label: 'STEEGFormer Base' },
      { href: '/docs/examples/steegformer-large/', label: 'STEEGFormer Large' },
      {
        href: '/docs/examples/steegformer-largev2/',
        label: 'STEEGFormer LargeV2',
      },
      { href: '/docs/examples/steegformer-small/', label: 'STEEGFormer Small' },
      {
        href: '/docs/examples/universal-brain-base/',
        label: 'Universal Brain Base',
      },
      {
        href: '/docs/examples/universal-brain-small/',
        label: 'Universal Brain Small',
      },
      {
        href: '/docs/examples/universal-brain-tiny/',
        label: 'Universal Brain Tiny',
      },
      {
        href: '/docs/examples/universal-brain-xtiny/',
        label: 'Universal Brain XTiny',
      },
      { href: '/docs/examples/zuna/', label: 'ZUNA' },
    ],
  },
];

export const DOCS_PAGES: DocsNavItem[] = DOCS_NAV.flatMap((g) => g.items);
