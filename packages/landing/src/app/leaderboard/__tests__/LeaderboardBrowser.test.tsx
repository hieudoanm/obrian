import { fireEvent, render, screen } from '@testing-library/react';
import { describe, expect, it } from 'vitest';

import LeaderboardBrowser from '../LeaderboardBrowser';
import type { LeaderboardData } from '@/lib/leaderboard';

const split = (ba: number) => ({
  accuracy: ba,
  balanced_accuracy: ba,
  n_splits: 5,
});

const DATA: LeaderboardData = {
  schema: 'obrian-leaderboard/1',
  generated_at: '2026-01-01T00:00:00+00:00',
  obrian_version: '0.1.0',
  device: 'cpu',
  tasks: {
    'eeg-mi': { modality: 'eeg', n_samples: 100, n_classes: 4 },
    'fmri-haxby': { modality: 'fmri', n_samples: 50, n_classes: 8 },
  },
  models: {
    'model-a': {
      params: 1_000_000,
      checkpoint: null,
      tasks: {
        'eeg-mi': {
          splits: { 'cross-subject': split(0.9) },
          n_samples: 100,
          embedding_dim: 256,
          error: null,
        },
        'fmri-haxby': {
          splits: { 'cross-subject': split(0.7) },
          n_samples: 50,
          embedding_dim: 768,
          error: null,
        },
      },
    },
    'model-b': {
      params: null,
      checkpoint: null,
      tasks: {
        'eeg-mi': {
          splits: { 'cross-subject': split(0.5) },
          n_samples: 100,
          embedding_dim: 128,
          error: null,
        },
        'fmri-haxby': {
          splits: {},
          n_samples: 0,
          embedding_dim: null,
          error: 'load failed',
        },
      },
    },
  },
  rankings: {
    tasks: {
      'eeg-mi': { 'model-a': 1, 'model-b': 2 },
      'fmri-haxby': { 'model-a': 1 },
    },
    overall: [
      { model: 'model-a', avg_rank: 1, top5_count: 2, n_tasks_ranked: 2 },
      { model: 'model-b', avg_rank: 2, top5_count: 1, n_tasks_ranked: 1 },
    ],
  },
};

const EMPTY: LeaderboardData = {
  schema: 'obrian-leaderboard/1',
  generated_at: '1970-01-01T00:00:00+00:00',
  obrian_version: 'dev',
  device: 'none',
  tasks: {},
  models: {},
  rankings: { tasks: {}, overall: [] },
};

describe('LeaderboardBrowser', () => {
  it('renders ranked rows with per-task scores', () => {
    render(<LeaderboardBrowser data={DATA} />);
    expect(screen.getByText('model-a')).toBeInTheDocument();
    expect(screen.getByText('model-b')).toBeInTheDocument();
    expect(screen.getByText('90.0')).toBeInTheDocument(); // eeg-mi score
    // model-b: params '—' + fmri error '—'
    expect(screen.getAllByText('—').length).toBeGreaterThanOrEqual(2);
  });

  it('sorts by model name', () => {
    const { container } = render(<LeaderboardBrowser data={DATA} />);
    fireEvent.click(screen.getByRole('button', { name: /Model/ }));
    const rows = [...container.querySelectorAll('tbody tr')];
    expect(rows[0].textContent).toContain('model-a');
    expect(rows[1].textContent).toContain('model-b');
  });

  it('filters by modality', () => {
    render(<LeaderboardBrowser data={DATA} />);
    fireEvent.click(screen.getByRole('button', { name: 'FMRI' }));
    // model-b has no successful fmri task → hidden
    expect(screen.queryByText('model-b')).not.toBeInTheDocument();
    expect(screen.getByText('model-a')).toBeInTheDocument();
  });

  it('shows the empty state when no results exist', () => {
    render(<LeaderboardBrowser data={EMPTY} />);
    expect(screen.getByText(/No benchmark results yet/)).toBeInTheDocument();
  });
});
