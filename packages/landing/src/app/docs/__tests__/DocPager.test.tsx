import { render, screen } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';
import DocPager from '../DocPager';

let pathname = '/docs/guides/quickstart/';
vi.mock('next/navigation', () => ({
  usePathname: () => pathname,
}));

describe('DocPager', () => {
  it('renders previous and next links for a middle page', () => {
    pathname = '/docs/guides/quickstart/';
    render(<DocPager />);
    expect(screen.getByRole('link', { name: /overview/i })).toHaveAttribute(
      'href',
      '/docs'
    );
    expect(
      screen.getByRole('link', { name: /cli reference/i })
    ).toHaveAttribute('href', '/docs/interfaces/cli');
  });

  it('renders only next on the first page', () => {
    pathname = '/docs/';
    render(<DocPager />);
    expect(screen.queryByText('← Previous')).not.toBeInTheDocument();
    expect(screen.getByText('Next →')).toBeInTheDocument();
  });

  it('renders only previous on the last page', () => {
    pathname = '/docs/examples/braindecode/zuna/';
    render(<DocPager />);
    expect(screen.getByText('← Previous')).toBeInTheDocument();
    expect(screen.queryByText('Next →')).not.toBeInTheDocument();
  });

  it('renders nothing for an unknown path', () => {
    pathname = '/docs/nope/';
    const { container } = render(<DocPager />);
    expect(container).toBeEmptyDOMElement();
  });
});
