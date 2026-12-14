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
      { href: '/docs/examples/braindecode/bbl/', label: 'BBL' },
      { href: '/docs/examples/braindecode/bendr/', label: 'BENDR' },
      {
        href: '/docs/examples/braindecode/biot/biot-six-datasets/',
        label: 'BIOT Six-Datasets',
      },
      {
        href: '/docs/examples/braindecode/biot/biot-prest/',
        label: 'BIOT-PREST',
      },
      {
        href: '/docs/examples/braindecode/biot/biot-shhs/',
        label: 'BIOT-SHHS',
      },
      { href: '/docs/examples/braindit/', label: 'Brain-DiT' },
      { href: '/docs/examples/brain-jepa/', label: 'Brain-JEPA' },
      { href: '/docs/examples/brainof/brainof/', label: 'Brain-OF' },
      {
        href: '/docs/examples/brainof/brainof-large/',
        label: 'Brain-OF Large',
      },
      { href: '/docs/examples/brainsemantoks/', label: 'Brain-Semantoks' },
      { href: '/docs/examples/braindecode/brainbert/', label: 'BrainBERT' },
      { href: '/docs/examples/braingfm/', label: 'BrainGFM' },
      { href: '/docs/examples/brainharmony/', label: 'BrainHarmony' },
      { href: '/docs/examples/brainlm/', label: 'BrainLM' },
      {
        href: '/docs/examples/braindecode/brainomni/brainomni-base/',
        label: 'BrainOmni Base',
      },
      {
        href: '/docs/examples/braindecode/brainomni/brainomni-tiny/',
        label: 'BrainOmni Tiny',
      },
      { href: '/docs/examples/brainpro/', label: 'BrainPro' },
      {
        href: '/docs/examples/braindecode/braintokenizer/',
        label: 'BrainTokenizer',
      },
      { href: '/docs/examples/braindecode/brant/', label: 'Brant' },
      { href: '/docs/examples/braindecode/cbramod/', label: 'CBraMod' },
      { href: '/docs/examples/braindecode/codebrain/', label: 'CodeBrain' },
      {
        href: '/docs/examples/braindecode/corteg/corteg-stanford-pooled/',
        label: 'CORTEG Stanford Pooled',
      },
      {
        href: '/docs/examples/braindecode/corteg/corteg-small/',
        label: 'CORTEG-Small',
      },
      { href: '/docs/examples/cortexmae/', label: 'CortexMAE' },
      {
        href: '/docs/examples/braindecode/diver1/diver-01s-tiny/',
        label: 'DIVER-1 0.1s Tiny',
      },
      {
        href: '/docs/examples/braindecode/diver1/diver-1s-small/',
        label: 'DIVER-1 1s Small',
      },
      { href: '/docs/examples/braindecode/duin/', label: 'DuIN' },
      {
        href: '/docs/examples/braindecode/eegdino/eegdino-medium/',
        label: 'EEG-DINO Medium',
      },
      {
        href: '/docs/examples/braindecode/eegdino/eegdino-small/',
        label: 'EEG-DINO Small',
      },
      {
        href: '/docs/examples/eegvjepa/eeg-vjepa-vit-b/',
        label: 'EEG-VJEPA ViT-B',
      },
      {
        href: '/docs/examples/eegvjepa/eeg-vjepa-vit-m/',
        label: 'EEG-VJEPA ViT-M',
      },
      { href: '/docs/examples/eeg-x/', label: 'EEG-X' },
      { href: '/docs/examples/braindecode/eegpt/', label: 'EEGPT' },
      { href: '/docs/examples/braindecode/epint/', label: 'EpiNT' },
      { href: '/docs/examples/fbert/fbert-1m/', label: 'F-BERT-1M' },
      { href: '/docs/examples/fbert/fbert-8m/', label: 'F-BERT-8M' },
      { href: '/docs/examples/fmri-lm/', label: 'fMRI-LM' },
      {
        href: '/docs/examples/braindecode/geonirs/geonirs-base/',
        label: 'GeoNIRS-Base',
      },
      {
        href: '/docs/examples/braindecode/geonirs/geonirs-large/',
        label: 'GeoNIRS-Large',
      },
      { href: '/docs/examples/braindecode/jungmae/', label: 'JungMAE' },
      { href: '/docs/examples/braindecode/labram/', label: 'LaBraM' },
      { href: '/docs/examples/luna/luna/', label: 'LUNA' },
      { href: '/docs/examples/luna/luna-huge/', label: 'LUNA-Huge' },
      { href: '/docs/examples/luna/luna-large/', label: 'LUNA-Large' },
      {
        href: '/docs/examples/lumamba/lejepa/',
        label: 'LuMamba LeJEPA',
      },
      { href: '/docs/examples/braindecode/mapa/', label: 'MAPA' },
      { href: '/docs/examples/meggpt/', label: 'MEG-GPT' },
      { href: '/docs/examples/braindecode/megxl/', label: 'MEGXL' },
      { href: '/docs/examples/mendr/', label: 'MENDR' },
      { href: '/docs/examples/braindecode/mirepnet/', label: 'MIRepNet' },
      { href: '/docs/examples/braindecode/mtrenirs/', label: 'MtReNIRS' },
      {
        href: '/docs/examples/braindecode/mvpformer/mvpformer-m-pretrained/',
        label: 'MVPFormer-M',
      },
      {
        href: '/docs/examples/braindecode/mvpformer/mvpformer-m-swec/',
        label: 'MVPFormer-M-SWEC',
      },
      {
        href: '/docs/examples/braindecode/mvpformer/mvpformer-s/',
        label: 'MVPFormer-S',
      },
      {
        href: '/docs/examples/braindecode/mvpformer/mvpformer-s-fnusa/',
        label: 'MVPFormer-S-FNUSE',
      },
      {
        href: '/docs/examples/braindecode/mvpformer/mvpformer-s-mayo/',
        label: 'MVPFormer-S-MAYO',
      },
      {
        href: '/docs/examples/braindecode/mvpformer/mvpformer-s-swec/',
        label: 'MVPFormer-S-SWEC',
      },
      {
        href: '/docs/examples/neuralace-eeg/neuralace-codec/',
        label: 'Neuralace Codec',
      },
      {
        href: '/docs/examples/neuralace-eeg/neuralace-eeg/',
        label: 'Neuralace EEG',
      },
      {
        href: '/docs/examples/neuralace-eeg/neuralace-eeg-raw/',
        label: 'Neuralace EEG Raw',
      },
      { href: '/docs/examples/neuro-gpt/', label: 'Neuro-GPT' },
      { href: '/docs/examples/neurolm/neurolm-b/', label: 'NeuroLM-B' },
      { href: '/docs/examples/neurolm/neurolm-l/', label: 'NeuroLM-L' },
      { href: '/docs/examples/neurolm/neurolm-xl/', label: 'NeuroLM-XL' },
      { href: '/docs/examples/braindecode/neurorvq/', label: 'NeuroRVQ' },
      { href: '/docs/examples/neurostorm/', label: 'NeuroSTORM' },
      { href: '/docs/examples/omnifmri/', label: 'Omni-fMRI' },
      { href: '/docs/examples/panluna/', label: 'PanLUNA' },
      { href: '/docs/examples/popt/', label: 'PopT' },
      { href: '/docs/examples/braindecode/pratibha2/', label: 'Pratibha2' },
      { href: '/docs/examples/reve/', label: 'REVE' },
      {
        href: '/docs/examples/braindecode/samba/samba-100s/',
        label: 'SAMBA-100s',
      },
      { href: '/docs/examples/braindecode/samba/samba-2s/', label: 'SAMBA-2s' },
      {
        href: '/docs/examples/braindecode/signaljepa/signal-jepa/',
        label: 'Signal-JEPA 62-ch',
      },
      {
        href: '/docs/examples/braindecode/signaljepa/signaljepa-contextual/',
        label: 'Signal-JEPA Contextual',
      },
      {
        href: '/docs/examples/braindecode/signaljepa/signal-jepa-without-chans/',
        label: 'Signal-JEPA No-Chans',
      },
      {
        href: '/docs/examples/braindecode/signaljepa/signaljepa-postlocal/',
        label: 'Signal-JEPA PostLocal',
      },
      {
        href: '/docs/examples/braindecode/signaljepa/signaljepa-prelocal/',
        label: 'Signal-JEPA PreLocal',
      },
      {
        href: '/docs/examples/braindecode/signaljepa/signaljepa-pretrained/',
        label: 'Signal-JEPA Pretrained',
      },
      { href: '/docs/examples/braindecode/sleepfm/', label: 'SleepFM' },
      {
        href: '/docs/examples/braindecode/sleepfmstager/',
        label: 'SleepFM Stager',
      },
      { href: '/docs/examples/spera-eeg/', label: 'SPERA-Base' },
      { href: '/docs/examples/scerebro/', label: 'S-CEReBrO' },
      { href: '/docs/examples/spotr/', label: 'SPOTR' },
      { href: '/docs/examples/tablet/', label: 'TABLeT' },
      {
        href: '/docs/examples/braindecode/steegformer/steegformer-base/',
        label: 'STEEGFormer Base',
      },
      {
        href: '/docs/examples/braindecode/steegformer/steegformer-large/',
        label: 'STEEGFormer Large',
      },
      {
        href: '/docs/examples/braindecode/steegformer/steegformer-largev2/',
        label: 'STEEGFormer LargeV2',
      },
      {
        href: '/docs/examples/braindecode/steegformer/steegformer-small/',
        label: 'STEEGFormer Small',
      },
      {
        href: '/docs/examples/facebook/universal-brain-base/',
        label: 'Universal Brain Base',
      },
      {
        href: '/docs/examples/facebook/universal-brain-small/',
        label: 'Universal Brain Small',
      },
      {
        href: '/docs/examples/facebook/universal-brain-tiny/',
        label: 'Universal Brain Tiny',
      },
      {
        href: '/docs/examples/facebook/universal-brain-xtiny/',
        label: 'Universal Brain XTiny',
      },
      { href: '/docs/examples/braindecode/zuna/', label: 'ZUNA' },
    ],
  },
];

export const DOCS_PAGES: DocsNavItem[] = DOCS_NAV.flatMap((g) => g.items);
