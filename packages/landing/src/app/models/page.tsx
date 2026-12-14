import type { Metadata } from 'next';
import type { FC } from 'react';

import { GENERATED_MODELS } from '@/lib/models.generated';

import ModelsBrowser from './ModelsBrowser';

export const metadata: Metadata = {
  title: 'Models',
  description:
    'Model library for obrian — Universal Brain plus foundation models across EEG, MEG, iEEG, fMRI and fNIRS.',
  alternates: { canonical: '/models/' },
};

const Models: FC = () => (
  <main className="mx-auto w-full max-w-6xl px-5 pt-20 pb-16">
    <h1 className="text-base-content m-0 mb-8 text-3xl leading-tight font-bold tracking-tight text-balance md:text-4xl">
      Models
    </h1>
    <p className="text-base-content/60 mb-8 max-w-2xl text-sm leading-relaxed">
      Generated from the canonical model manifests.
      &quot;Inference-verified&quot; is per modality: a verified EEG path does
      not imply MEG, iEEG, fMRI or fNIRS has been run.
    </p>
    <ModelsBrowser models={GENERATED_MODELS} />
  </main>
);

export default Models;
