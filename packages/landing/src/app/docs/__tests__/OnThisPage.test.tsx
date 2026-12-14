import { render, screen } from '@testing-library/react';
import { describe, expect, it } from 'vitest';
import OnThisPage from '../OnThisPage';

const ITEMS = [
  { id: 'first', label: 'First section' },
  { id: 'second', label: 'Second section' },
];

describe('OnThisPage', () => {
  it('renders anchor links for each item', () => {
    render(<OnThisPage items={ITEMS} />);
    expect(screen.getByText('On this page')).toBeInTheDocument();
    expect(screen.getByRole('link', { name: 'First section' })).toHaveAttribute(
      'href',
      '#first'
    );
    expect(
      screen.getByRole('link', { name: 'Second section' })
    ).toHaveAttribute('href', '#second');
  });

  it('handles an empty item list', () => {
    render(<OnThisPage items={[]} />);
    expect(screen.getByText('On this page')).toBeInTheDocument();
  });

  it('ignores non-intersecting observer entries', () => {
    document.body.insertAdjacentHTML(
      'beforeend',
      '<div id="first"></div><div id="second"></div>'
    );
    const Original = globalThis.IntersectionObserver;
    globalThis.IntersectionObserver = class {
      constructor(private cb: IntersectionObserverCallback) {}
      observe(target: Element) {
        this.cb(
          [
            {
              isIntersecting: false,
              target,
            } as IntersectionObserverEntry,
          ],
          this as unknown as IntersectionObserver
        );
      }
      unobserve() {}
      disconnect() {}
      takeRecords() {
        return [];
      }
      readonly root = null;
      readonly rootMargin = '0px';
      readonly scrollMargin = '0px';
      readonly thresholds = [0];
    } as unknown as typeof IntersectionObserver;
    try {
      render(<OnThisPage items={ITEMS} />);
      // nothing intersected, so the first item stays active
      expect(screen.getByRole('link', { name: 'First section' })).toHaveClass(
        'font-semibold'
      );
    } finally {
      globalThis.IntersectionObserver = Original;
      document.body.innerHTML = '';
    }
  });
});
