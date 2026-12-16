import { render, screen } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';

// The committed data file is refreshed by CI from real benchmark runs, so
// mock it to keep the empty-state assertion deterministic.
vi.mock('@/data/leaderboard.json', () => ({
  default: {
    schema: 'obrian-leaderboard/1',
    generated_at: '1970-01-01T00:00:00+00:00',
    obrian_version: 'dev',
    device: 'none',
    tasks: {},
    models: {},
    rankings: { tasks: {}, overall: [] },
  },
}));

import Leaderboard, { metadata } from '../page';

describe('Leaderboard page', () => {
  it('exports metadata with a canonical', () => {
    expect(metadata.title).toBe('Leaderboard');
    expect(metadata.alternates?.canonical).toBe('/leaderboard/');
  });

  it('renders the heading and seed empty state', () => {
    render(<Leaderboard />);
    expect(
      screen.getByRole('heading', { name: 'Leaderboard' })
    ).toBeInTheDocument();
    // epoch generated_at → "Awaiting first CI benchmark run"
    expect(
      screen.getByText(/Awaiting first CI benchmark run/)
    ).toBeInTheDocument();
  });
});
