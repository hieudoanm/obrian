'use client';

import { useMemo, useState } from 'react';
import type { FC } from 'react';

export interface ModalityVerification {
  implemented: boolean;
  tested: boolean;
  inference_verified: boolean;
  hardware_verified: string[];
}

export interface ModelLicense {
  code: string;
  weights: string;
}

export interface ModelEntry {
  id: string;
  name: string;
  provider: string;
  description: string;
  modalities: string[];
  publishedModalities?: string[];
  verification?: Record<string, ModalityVerification>;
  license?: ModelLicense;
  status?: string;
  /** Raw parameter count from the manifest, used for sorting. */
  params?: number | null;
  tags: string[];
  specs: string[];
  upstream: string;
}

const SORTS = ['Name', 'Params'] as const;
const MODALITY_FILTERS = [
  'All',
  'eeg',
  'meg',
  'ieeg',
  'fmri',
  'fnirs',
] as const;

const PARAM_UNITS: Record<string, number> = { K: 1e3, M: 1e6, B: 1e9 };

const paramsFromSpec = (m: ModelEntry): number => {
  for (const s of m.specs) {
    const match = s.match(/([\d.]+)\s*([KMB])\s*params/i);
    if (match) {
      return parseFloat(match[1]) * PARAM_UNITS[match[2].toUpperCase()];
    }
  }
  return -1;
};

const paramsOf = (m: ModelEntry): number => {
  if (typeof m.params === 'number' && Number.isFinite(m.params))
    return m.params;
  return paramsFromSpec(m);
};

const verifiedSummary = (m: ModelEntry): string => {
  const verified = Object.entries(m.verification ?? {})
    .filter(([, v]) => v.inference_verified)
    .map(([modality, v]) => {
      const devices = v.hardware_verified.length
        ? v.hardware_verified.join(', ')
        : 'device unknown';
      return `${modality} (${devices})`;
    });
  return verified.length
    ? `Inference-verified: ${verified.join(', ')}`
    : 'Inference-verified: none yet';
};

const publishedSummary = (m: ModelEntry): string | null => {
  const published = m.publishedModalities ?? m.modalities;
  const extra = published.filter(
    (modality) => !m.modalities.includes(modality)
  );
  return extra.length
    ? `Published upstream, not implemented: ${extra.join(', ')}`
    : null;
};

const Chip: FC<{
  active: boolean;
  onClick?: () => void;
  children: string;
}> = ({ active, onClick, children }) => (
  <button
    type="button"
    onClick={onClick}
    className={`rounded-full border px-3 py-1 text-xs font-medium transition-colors ${
      active
        ? 'border-primary bg-primary text-primary-content'
        : 'border-base-300 text-base-content/70 hover:border-primary/50'
    }`}>
    {children}
  </button>
);

const ModelsBrowser: FC<{ models: ModelEntry[] }> = ({ models }) => {
  const [sort, setSort] = useState<(typeof SORTS)[number]>('Name');
  const [modality, setModality] =
    useState<(typeof MODALITY_FILTERS)[number]>('All');
  const [query, setQuery] = useState('');

  const visible = useMemo(() => {
    const q = query.trim().toLowerCase();
    let out = models.filter((m) => {
      if (modality !== 'All' && !m.modalities.includes(modality)) return false;
      if (
        q &&
        ![m.id, m.name, m.provider, m.description, ...m.tags]
          .join(' ')
          .toLowerCase()
          .includes(q)
      )
        return false;
      return true;
    });
    if (sort === 'Name') {
      out = [...out].sort((a, b) => a.id.localeCompare(b.id));
    } else {
      out = [...out].sort((a, b) => paramsOf(b) - paramsOf(a));
    }
    return out;
  }, [models, sort, modality, query]);

  return (
    <>
      <div className="mb-8 flex items-center gap-5 text-sm">
        {SORTS.map((s) => (
          <button
            key={s}
            type="button"
            onClick={() => setSort(s)}
            className={`pb-1 transition-colors ${
              sort === s
                ? 'text-base-content border-primary border-b-2 font-semibold'
                : 'text-base-content/50 hover:text-base-content'
            }`}>
            {s}
          </button>
        ))}
      </div>

      <section className="border-base-300 mb-10 rounded-xl border p-4">
        <h2 className="text-base-content/80 m-0 mb-4 text-sm font-semibold">
          Filters
        </h2>
        <div className="flex flex-wrap items-center gap-x-8 gap-y-3">
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-base-content/50 w-16 text-xs">
              Modalities
            </span>
            {MODALITY_FILTERS.map((f) => (
              <Chip
                key={f}
                active={modality === f}
                onClick={() => setModality(f)}>
                {f.toUpperCase()}
              </Chip>
            ))}
          </div>
        </div>
      </section>

      <div className="mb-8 flex items-center gap-3">
        {/* eslint-disable-next-line @next/next/no-img-element -- static SVG asset */}
        <img
          src={`${process.env.NODE_ENV === 'production' ? '/obrian' : ''}/logo.svg`}
          alt=""
          className="h-8 w-8 rounded"
        />
        <span className="text-base-content/60 hidden text-sm sm:inline">
          Found {visible.length} / {models.length} models
        </span>
        <input
          type="search"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="Search models"
          className="input input-bordered ml-auto w-full max-w-xs rounded-full"
        />
      </div>

      <div className="border-base-300 overflow-hidden rounded-2xl border">
        <div className="bg-base-300 grid grid-cols-1 gap-px sm:grid-cols-2 lg:grid-cols-3">
          {visible.map((m) => {
            const published = publishedSummary(m);
            return (
              <article
                key={m.id}
                className="group bg-base-100 hover:bg-base-200 cursor-pointer p-4 transition-colors">
                <h2 className="text-base-content m-0 text-base font-semibold">
                  {m.id}
                </h2>
                <p className="text-base-content/50 m-0 mt-0.5 text-xs">
                  {m.provider} · {m.status ?? 'experimental'}
                </p>
                <p className="text-base-content/60 m-0 mt-1 text-xs">
                  {m.tags.join(' ')}
                </p>
                <p className="text-base-content/70 mt-2 mb-0 line-clamp-3 text-sm leading-relaxed">
                  {m.description}
                </p>
                <p className="text-base-content/60 m-0 mt-2 text-xs">
                  {verifiedSummary(m)}
                </p>
                {published && (
                  <p className="text-base-content/50 m-0 mt-1 text-xs">
                    {published}
                  </p>
                )}
                <p className="text-base-content/50 m-0 mt-1 text-xs">
                  Weights: {m.license?.weights ?? 'unknown'}
                </p>
                <div className="text-base-content/40 mt-3 flex items-center justify-between text-xs">
                  <span>{m.specs.join(' · ')}</span>
                  <a
                    href={m.upstream}
                    target="_blank"
                    rel="noreferrer"
                    onClick={(e) => e.stopPropagation()}
                    className="hover:text-primary transition-colors">
                    weights ↗
                  </a>
                </div>
              </article>
            );
          })}
          {visible.length === 0 && (
            <p className="text-base-content/50 bg-base-100 col-span-full py-10 text-center text-sm">
              No models match your filters.
            </p>
          )}
        </div>
      </div>
    </>
  );
};

export default ModelsBrowser;
