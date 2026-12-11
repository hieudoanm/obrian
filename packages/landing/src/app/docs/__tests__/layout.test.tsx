import { render, screen } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';
import DocsLayout from '../layout';

vi.mock('next/navigation', () => ({
  usePathname: () => '/docs/',
}));

describe('DocsLayout', () => {
  it('renders children with the docs nav and theme script', () => {
    const { container } = render(
      <DocsLayout>
        <p>doc body</p>
      </DocsLayout>
    );
    expect(screen.getByText('doc body')).toBeInTheDocument();
    expect(screen.getAllByLabelText('Docs').length).toBeGreaterThan(0);
    expect(container.querySelector('script')?.innerHTML).toContain('obr-dark');
  });

  it('renders the mobile docs-sections menu', () => {
    render(
      <DocsLayout>
        <p>doc body</p>
      </DocsLayout>
    );
    expect(screen.getByText('Docs sections')).toBeInTheDocument();
  });
});
