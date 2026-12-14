import type { MetadataRoute } from 'next';
import { describe, expect, it } from 'vitest';
import sitemap from '../sitemap';

describe('sitemap', () => {
  it('returns the site root, top-level pages and docs pages', () => {
    const entries: MetadataRoute.Sitemap = sitemap();
    const urls = entries.map((e) => e.url);
    expect(urls[0]).toBe('https://hieudoanm.github.io/obrian/');
    expect(urls).toContain('https://hieudoanm.github.io/obrian/downloads/');
    expect(urls).toContain('https://hieudoanm.github.io/obrian/models/');
    expect(urls).toContain('https://hieudoanm.github.io/obrian/docs/');
    expect(urls).toContain(
      'https://hieudoanm.github.io/obrian/docs/interfaces/cli/'
    );
    expect(urls).toContain(
      'https://hieudoanm.github.io/obrian/docs/examples/braindecode/bendr/'
    );
    expect(new Set(urls).size).toBe(urls.length);
  });
});
