import { describe, expect, it } from 'vitest';
import { docText, getDocSlugs, readDoc } from '@/lib/docs';

describe('getDocSlugs', () => {
  it('returns the index and every docs page', () => {
    const slugs = getDocSlugs();
    expect(slugs).toContain('');
    for (const slug of [
      'guides/quickstart',
      'interfaces/cli',
      'interfaces/sdk',
      'interfaces/api',
      'reference/models',
      'reference/formats',
      'reference/provenance',
      'reference/config',
      'reference/errors',
      'examples/braindecode/bendr',
      'examples/brainof/brainof',
    ]) {
      expect(slugs).toContain(slug);
    }
  });

  it('returns unique sorted slugs', () => {
    const slugs = getDocSlugs();
    expect(new Set(slugs).size).toBe(slugs.length);
    expect([...slugs].sort()).toEqual(slugs);
  });
});

describe('readDoc', () => {
  it('reads README.md for the index slug', () => {
    expect(readDoc('')).toContain('brain foundation models');
  });

  it('reads a nested doc', () => {
    expect(readDoc('examples/braindecode/bendr')).toContain('BENDR');
  });
});

describe('docText', () => {
  it('strips markdown to plain text', () => {
    const text = docText('# Title\n\nSome **bold** [link](https://x.dev).');
    expect(text).toContain('Title');
    expect(text).toContain('bold');
    expect(text).not.toContain('<');
    expect(text).not.toContain('**');
  });

  it('decodes HTML entities', () => {
    expect(docText('a &lt; b &amp; c')).toContain('a < b & c');
  });

  it('leaves unknown entities untouched', () => {
    expect(docText('a &copy b &unknown;')).toContain('&unknown;');
  });

  it('strips script and style blocks', () => {
    const text = docText('<script>alert(1)</script><style>x{}</style>hi');
    expect(text).not.toContain('alert');
    expect(text).not.toContain('x{}');
    expect(text).toContain('hi');
  });
});
