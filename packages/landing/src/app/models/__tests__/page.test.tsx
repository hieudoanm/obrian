import { fireEvent, render, screen } from '@testing-library/react';
import { describe, expect, it } from 'vitest';
import Models, { metadata } from '../page';

describe('Models', () => {
  it('exports metadata with a canonical', () => {
    expect(metadata.title).toBe('Models');
    expect(metadata.alternates?.canonical).toBe('/models/');
  });

  it('renders the registry through the browser', () => {
    const { container } = render(<Models />);
    expect(screen.getByRole('heading', { name: 'Models' })).toBeInTheDocument();
    expect(container.textContent).toMatch(/Found \d+ \/ \d+ models/);
    expect(screen.getByText('universal-brain-base')).toBeInTheDocument();
    expect(screen.getByText('brainof')).toBeInTheDocument();
    expect(screen.getByText('brainlm')).toBeInTheDocument();
  });

  it('sorts generated models by params descending', () => {
    const { container } = render(<Models />);
    fireEvent.click(screen.getByRole('button', { name: 'Params' }));
    const ids = [...container.querySelectorAll('article h2')].map(
      (h) => h.textContent
    );
    // labram-at-scale-quark-giant (1.97B) is the largest declared model;
    // undeclared params sort last.
    expect(ids[0]).toBe('labram-at-scale-quark-giant');
    expect(ids).toHaveLength(132);
    expect(screen.getAllByText(/M params/).length).toBeGreaterThan(0);
  });
});
