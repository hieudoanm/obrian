import { render, screen } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import RootLayout from '../layout';

describe('RootLayout', () => {
  it('renders children inside the document', () => {
    render(
      <RootLayout>
        <p>page content</p>
      </RootLayout>
    );
    expect(screen.getByText('page content')).toBeInTheDocument();
  });

  it('renders the navbar links and footer', () => {
    render(
      <RootLayout>
        <p>content</p>
      </RootLayout>
    );
    for (const label of ['Downloads', 'Models', 'Docs']) {
      expect(
        screen.getAllByRole('link', { name: label }).length
      ).toBeGreaterThan(0);
    }
    expect(
      screen.getByText(/multiple brain foundation models/i)
    ).toBeInTheDocument();
  });

  it('emits JSON-LD structured data', () => {
    const { container } = render(
      <RootLayout>
        <p>content</p>
      </RootLayout>
    );
    const script = container.querySelector(
      'script[type="application/ld+json"]'
    );
    expect(script).not.toBeNull();
    const json = JSON.parse(script!.innerHTML);
    expect(json['@graph'][0]['@type']).toBe('WebSite');
    expect(json['@graph'][1]['@type']).toBe('SoftwareApplication');
  });

  afterEach(() => {
    vi.unstubAllEnvs();
    vi.resetModules();
  });

  it('prefixes asset URLs with the production basePath', async () => {
    vi.stubEnv('NODE_ENV', 'production');
    vi.resetModules();
    const { metadata } = await import('../layout');
    expect(metadata.openGraph?.images).toEqual(['/obrian/og.png']);
    expect(metadata.twitter?.images).toEqual(['/obrian/og.png']);
    expect(metadata.icons).toMatchObject({
      icon: [
        { url: '/obrian/favicon.svg', type: 'image/svg+xml' },
        { url: '/obrian/favicon.ico', sizes: 'any' },
      ],
    });
  });
});
