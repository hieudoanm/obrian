import { render, screen } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';
import DocsNav from '../DocsNav';
import { DOCS_NAV, DOCS_PAGES } from '../nav';

let pathname = '/docs/';
vi.mock('next/navigation', () => ({
  usePathname: () => pathname,
}));

describe('nav', () => {
  it('groups cover every docs page exactly once', () => {
    const hrefs = DOCS_NAV.flatMap((g) => g.items.map((i) => i.href));
    expect(new Set(hrefs).size).toBe(hrefs.length);
    expect(DOCS_PAGES).toHaveLength(hrefs.length);
  });
});

describe('DocsNav', () => {
  it('renders every group and highlights the active page', () => {
    pathname = '/docs/interfaces/cli/';
    render(<DocsNav />);
    for (const g of DOCS_NAV) {
      expect(screen.getByText(g.group)).toBeInTheDocument();
    }
    const active = screen.getByRole('link', { name: 'CLI reference' });
    expect(active.className).toContain('text-primary');
  });

  it('matches the index path without a trailing slash', () => {
    pathname = '/docs';
    render(<DocsNav />);
    expect(screen.getByRole('link', { name: 'Overview' }).className).toContain(
      'text-primary'
    );
  });
});
