import { render, screen } from '@testing-library/react';
import { describe, expect, it } from 'vitest';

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
    // committed seed has generated_at=epoch → "Awaiting first CI benchmark run"
    expect(
      screen.getByText(/Awaiting first CI benchmark run/)
    ).toBeInTheDocument();
  });
});
