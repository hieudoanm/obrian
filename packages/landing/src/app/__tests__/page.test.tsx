import { render, screen } from '@testing-library/react';
import { describe, expect, it } from 'vitest';
import Home, { metadata } from '../page';

describe('Home', () => {
  it('exports metadata with a canonical', () => {
    expect(metadata.title).toBe('Home');
    expect(metadata.alternates?.canonical).toBe('/');
  });

  it('renders the hero and primary actions', () => {
    render(<Home />);
    expect(
      screen.getByRole('heading', {
        name: /run multiple brain foundation models/i,
      })
    ).toBeInTheDocument();
    expect(screen.getByRole('link', { name: 'Download' })).toHaveAttribute(
      'href',
      '/downloads'
    );
    expect(screen.getByRole('link', { name: 'Read docs' })).toHaveAttribute(
      'href',
      '/docs'
    );
  });
});
