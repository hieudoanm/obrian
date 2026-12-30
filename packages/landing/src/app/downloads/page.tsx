import type { Metadata } from 'next';
import type { FC } from 'react';
import Link from 'next/link';
import { PiTerminal } from 'react-icons/pi';

import CliBlock from '@/components/CliBlock';
import { GITHUB, INSTALL_COMMAND, PIP_COMMAND, PYPI } from '@/lib/release';

export const metadata: Metadata = {
  title: 'Downloads',
  description:
    'Install obrian from PyPI with uv or pip — extras add Hugging Face downloads, torch inference and the REST server.',
  alternates: { canonical: '/downloads/' },
};

const AGENT_PROMPT = `Set up obrian so I can run multiple brain foundation models.

obrian is the Ollama equivalent for EEG, MEG, iEEG, fMRI and fNIRS foundation models. It runs open models locally on this computer.

Before you do anything, read the docs: https://hieudoanm.github.io/obrian/docs/

Then:
1. If the obrian command is not installed, install it. On macOS or Linux, run: ${INSTALL_COMMAND}.
2. Ask me what brain data I want to encode and which model to use (obrian search lists the registry).
3. Pull the model with: obrian pull <model-id>
4. Run inference with: obrian run <model-id> -i <recording> -m <modality>`;

const Downloads: FC = () => (
  <main className="mx-auto w-full max-w-6xl px-5 pt-20 pb-16">
    <h1 className="text-base-content m-0 text-3xl leading-tight font-bold tracking-tight text-balance md:text-5xl">
      Download obrian
    </h1>
    <p className="text-base-content/60 mt-4 text-lg">
      Get started by installing obrian from{' '}
      <a
        href={PYPI}
        target="_blank"
        rel="noreferrer"
        className="link link-primary">
        PyPI
      </a>{' '}
      — Python 3.12+.
    </p>

    <section className="mt-12">
      <h2 className="text-base-content m-0 mb-6 flex items-center gap-2 text-xl font-bold">
        <PiTerminal className="h-5 w-5" /> Install
      </h2>
      <div className="space-y-8">
        <div>
          <h3 className="text-base-content/80 m-0 mb-3 text-sm font-semibold">
            uv{' '}
            <span className="text-base-content/40 font-normal">
              (recommended)
            </span>
          </h3>
          <CliBlock label="terminal" lines={[`$ ${INSTALL_COMMAND}`]} />
        </div>
        <div>
          <h3 className="text-base-content/80 m-0 mb-3 text-sm font-semibold">
            pip
          </h3>
          <CliBlock label="terminal" lines={[`$ ${PIP_COMMAND}`]} />
        </div>
        <div>
          <h3 className="text-base-content/80 m-0 mb-3 text-sm font-semibold">
            From source
          </h3>
          <CliBlock
            label="terminal"
            lines={[
              `$ git clone ${GITHUB}.git`,
              '$ cd obrian/packages/libs/obrian && uv sync --extra dev',
            ]}
          />
        </div>
      </div>
      <p className="text-base-content/50 mt-6 mb-0 text-sm">
        Extras: <code>[hf]</code> Hugging Face downloads · <code>[models]</code>{' '}
        torch + MNE for FIF/EDF inputs and inference · <code>[serve]</code> REST
        API · <code>[sdk]</code> HTTP client · <code>[nifti]</code> NIfTI/CIFTI
        fMRI ingestion · <code>[parcellate]</code> atlas parcellation ·{' '}
        <code>[xdf]</code> Lab Streaming Layer · <code>[neo]</code>{' '}
        Blackrock/Neuralynx/Plexon · <code>[nwb]</code> Neurodata Without
        Borders · <code>[lsl]</code> live stream inference ·{' '}
        <code>[benchmark]</code> the Benchmark Lab and downstream probes ·{' '}
        <code>[braindecode]</code> the braindecode-family adapters ·{' '}
        <code>[universal-brain]</code>, <code>[brainof]</code> and{' '}
        <code>[brainlm]</code> model-family extras — every model family ships
        its own extra, see <code>obrian show &lt;model&gt;</code>.{' '}
        <a
          href={PYPI}
          target="_blank"
          rel="noreferrer"
          className="link link-primary">
          PyPI project ↗
        </a>
      </p>
    </section>

    <section className="mt-14">
      <h2 className="text-base-content m-0 mb-6 text-xl font-bold">Serve</h2>
      <CliBlock
        label="terminal"
        lines={['$ obrian serve --port 11435', '# binds 127.0.0.1 only']}
      />
      <p className="text-base-content/60 mt-4 mb-0 text-sm leading-relaxed">
        Local REST API: <code>/api/models</code>, <code>/api/encode</code>,
        load/unload. Python client:{' '}
        <code>from obrian.sdk import BrainClient</code>. In-process SDK:{' '}
        <code>from obrian import BrainRuntime</code>.
      </p>
    </section>

    <section className="mt-14">
      <h2 className="text-base-content m-0 mb-2 text-xl font-bold">
        Building with an agent?
      </h2>
      <p className="text-base-content/60 mt-0 mb-4 text-sm">
        Paste this prompt into your coding agent to set up obrian.
      </p>
      <CliBlock label="prompt" lines={AGENT_PROMPT.split('\n')} />
    </section>

    <div className="mt-14 flex flex-wrap gap-3">
      <Link href="/docs/" className="btn btn-primary btn-sm">
        Read the docs
      </Link>
      <a
        href={GITHUB}
        target="_blank"
        rel="noreferrer"
        className="btn btn-outline btn-sm">
        GitHub
      </a>
    </div>
  </main>
);

export default Downloads;
