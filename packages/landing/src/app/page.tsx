import type { Metadata } from 'next';
import type { FC } from 'react';
import Link from 'next/link';

export const metadata: Metadata = {
  title: 'Home',
  description:
    'Run multiple brain foundation models — the Ollama experience for EEG, MEG, iEEG, fMRI and fNIRS.',
  alternates: { canonical: '/' },
};

const Home: FC = () => (
  <main className="mx-auto flex w-full max-w-6xl flex-1 flex-col items-center justify-center px-5 py-16 text-center">
    <h1 className="text-base-content m-0 max-w-4xl text-4xl leading-[1.1] font-bold tracking-tight text-balance md:text-6xl">
      Run multiple brain foundation models.
    </h1>
    <p className="text-base-content/60 mt-6 max-w-2xl text-lg md:text-xl">
      The Ollama experience for neuroscience — discover, pull and run open brain
      models on your own EEG, MEG, iEEG, fMRI and fNIRS recordings. One runtime
      behind a CLI, a Python SDK and a local REST API.
    </p>
    <div className="mt-8 flex flex-wrap justify-center gap-3">
      <Link href="/downloads/" className="btn btn-primary btn-lg">
        Download
      </Link>
      <Link href="/docs/" className="btn btn-ghost btn-lg">
        Read docs
      </Link>
    </div>
  </main>
);

export default Home;
