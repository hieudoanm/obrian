import { render, screen } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';
import DocsPage from '../DocsPage';

vi.mock('next/navigation', () => ({
  usePathname: () => '/docs/interfaces/cli/',
}));

describe('DocsPage', () => {
  it('renders the title, content and TOC', () => {
    render(
      <DocsPage
        title="CLI reference"
        toc={[{ id: 'obr-ps', label: 'obrian ps' }]}>
        <p>body copy</p>
      </DocsPage>
    );
    expect(
      screen.getByRole('heading', { name: 'CLI reference' })
    ).toBeInTheDocument();
    expect(screen.getByText('body copy')).toBeInTheDocument();
    expect(screen.getByText('On this page')).toBeInTheDocument();
    expect(screen.getByRole('link', { name: 'obrian ps' })).toHaveAttribute(
      'href',
      '#obr-ps'
    );
  });

  it('renders the previous/next pager', () => {
    render(
      <DocsPage title="T" toc={[]}>
        <p>x</p>
      </DocsPage>
    );
    expect(screen.getByLabelText('Docs pagination')).toBeInTheDocument();
  });
});
