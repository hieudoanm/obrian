import { render, screen } from '@testing-library/react';
import { describe, expect, it } from 'vitest';
import Downloads, { metadata } from '../page';

describe('Downloads', () => {
  it('exports metadata with a canonical', () => {
    expect(metadata.title).toBe('Downloads');
    expect(metadata.alternates?.canonical).toBe('/downloads/');
  });

  it('renders install methods for uv and source', () => {
    render(<Downloads />);
    expect(
      screen.getByRole('heading', { name: /download obrian/i })
    ).toBeInTheDocument();
    expect(screen.getAllByText(/uv tool install/).length).toBeGreaterThan(0);
    expect(screen.getAllByText(/obrian/).length).toBeGreaterThan(0);
    expect(screen.getByText(/git clone/)).toBeInTheDocument();
  });

  it('renders the serve command and agent prompt', () => {
    render(<Downloads />);
    expect(screen.getByText(/obrian serve --port 11435/)).toBeInTheDocument();
    expect(screen.getByText(/Set up obrian/)).toBeInTheDocument();
    expect(
      screen.getByRole('link', { name: /read the docs/i })
    ).toHaveAttribute('href', '/docs');
  });
});
