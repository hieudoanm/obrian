import { fireEvent, render, screen } from '@testing-library/react';
import { describe, expect, it } from 'vitest';
import ModelsBrowser from '../ModelsBrowser';
import type { ModelEntry } from '../ModelsBrowser';

const MODELS: ModelEntry[] = [
  {
    id: 'alpha-eeg',
    name: 'Alpha',
    provider: 'acme',
    description: 'An EEG model.',
    modalities: ['eeg'],
    tags: ['eeg'],
    specs: ['1M params'],
    upstream: 'https://example.com/alpha',
  },
  {
    id: 'beta-fmri',
    name: 'Beta',
    provider: 'globex',
    description: 'An fMRI model.',
    modalities: ['fmri'],
    tags: ['fmri'],
    specs: [],
    upstream: 'https://example.com/beta',
  },
];

describe('ModelsBrowser', () => {
  it('lists all models by default', () => {
    render(<ModelsBrowser models={MODELS} />);
    expect(screen.getByText('Found 2 / 2 models')).toBeInTheDocument();
    expect(screen.getByText('alpha-eeg')).toBeInTheDocument();
    expect(screen.getByText('beta-fmri')).toBeInTheDocument();
  });

  it('filters by search query', () => {
    render(<ModelsBrowser models={MODELS} />);
    fireEvent.change(screen.getByPlaceholderText('Search models'), {
      target: { value: 'fmri' },
    });
    expect(screen.getByText('Found 1 / 2 models')).toBeInTheDocument();
    expect(screen.queryByText('alpha-eeg')).not.toBeInTheDocument();
    expect(screen.getByText('beta-fmri')).toBeInTheDocument();
  });

  it('filters by modality chip', () => {
    render(<ModelsBrowser models={MODELS} />);
    fireEvent.click(screen.getByRole('button', { name: 'EEG' }));
    expect(screen.getByText('Found 1 / 2 models')).toBeInTheDocument();
    expect(screen.getByText('alpha-eeg')).toBeInTheDocument();
  });

  it('shows the empty state when nothing matches', () => {
    render(<ModelsBrowser models={MODELS} />);
    fireEvent.change(screen.getByPlaceholderText('Search models'), {
      target: { value: 'zzz-no-match' },
    });
    expect(
      screen.getByText('No models match your filters.')
    ).toBeInTheDocument();
  });

  it('sorts by name when the Name tab is active', () => {
    const { container } = render(
      <ModelsBrowser models={[...MODELS].reverse()} />
    );
    fireEvent.click(screen.getByRole('button', { name: 'Name' }));
    const ids = [...container.querySelectorAll('article h2')].map(
      (h) => h.textContent
    );
    expect(ids).toEqual(['alpha-eeg', 'beta-fmri']);
  });

  it('links out to upstream weights', () => {
    render(<ModelsBrowser models={MODELS} />);
    const link = screen.getAllByRole('link', { name: /weights/ })[0];
    expect(link).toHaveAttribute('href', 'https://example.com/alpha');
    fireEvent.click(link);
  });
});

describe('verification and license display', () => {
  const RICH: ModelEntry = {
    ...MODELS[0],
    id: 'gamma',
    status: 'stable',
    publishedModalities: ['eeg', 'meg'],
    license: { code: 'MIT', weights: 'CC-BY-4.0' },
    params: 42,
    verification: {
      eeg: {
        implemented: true,
        tested: true,
        inference_verified: true,
        hardware_verified: ['mps'],
      },
      meg: {
        implemented: true,
        tested: false,
        inference_verified: true,
        hardware_verified: [],
      },
    },
  };

  it('renders verified modalities, published extras and license', () => {
    render(<ModelsBrowser models={[RICH]} />);
    expect(
      screen.getByText(
        /Inference-verified: eeg \(mps\), meg \(device unknown\)/
      )
    ).toBeInTheDocument();
    expect(
      screen.getByText(/Published upstream, not implemented: meg/)
    ).toBeInTheDocument();
    expect(screen.getByText(/Weights: CC-BY-4\.0/)).toBeInTheDocument();
    expect(screen.getByText(/stable/)).toBeInTheDocument();
  });

  it('prefers the manifest params field over spec parsing', () => {
    const { container } = render(<ModelsBrowser models={[RICH]} />);
    fireEvent.click(screen.getByRole('button', { name: 'Params' }));
    expect(container.querySelector('article h2')).toHaveTextContent('gamma');
  });
});

describe('Params sort', () => {
  const PARAM_MODELS: ModelEntry[] = [
    { ...MODELS[0], id: 'small', specs: ['1M params'] },
    { ...MODELS[1], id: 'big', specs: ['500M params'] },
    { ...MODELS[0], id: 'unknown', specs: [] },
  ];

  it('sorts by params descending, unknown last', () => {
    const { container } = render(<ModelsBrowser models={PARAM_MODELS} />);
    fireEvent.click(screen.getByRole('button', { name: 'Params' }));
    const ids = [...container.querySelectorAll('article h2')].map(
      (h) => h.textContent
    );
    expect(ids).toEqual(['big', 'small', 'unknown']);
  });
});
