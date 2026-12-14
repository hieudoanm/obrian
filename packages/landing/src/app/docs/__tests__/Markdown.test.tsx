import { render, screen } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import Markdown, { getDocToc } from '../Markdown';

describe('getDocToc', () => {
  it('extracts h2 headings with slugified ids', () => {
    const toc = getDocToc('interfaces/cli');
    expect(toc.length).toBeGreaterThan(0);
    for (const item of toc) {
      expect(item.id).toMatch(/^[a-z0-9-]+$/);
      expect(item.label.length).toBeGreaterThan(0);
    }
  });

  it('decodes entities in labels', () => {
    const toc = getDocToc('interfaces/cli');
    const pull = toc.find((t) => t.label.includes('obrian pull'));
    expect(pull).toBeDefined();
    expect(pull!.label).toContain('<id>');
  });
});

describe('Markdown', () => {
  it('renders markdown to HTML', () => {
    const { container } = render(<Markdown slug="guides/quickstart" />);
    expect(container.querySelector('h2')).not.toBeNull();
    expect(container.querySelector('code, pre')).not.toBeNull();
  });

  it('injects heading ids for anchors', () => {
    const { container } = render(<Markdown slug="interfaces/cli" />);
    expect(container.querySelector('h2[id]')).not.toBeNull();
  });

  it('replaces component placeholders with React nodes', () => {
    render(
      <Markdown slug="" components={{ Guides: <div>guides-slot</div> }} />
    );
    expect(screen.getByText('guides-slot')).toBeInTheDocument();
  });

  afterEach(() => {
    vi.unstubAllEnvs();
    vi.resetModules();
  });

  it('prefixes internal links with the production basePath', async () => {
    vi.stubEnv('NODE_ENV', 'production');
    vi.resetModules();
    const { default: ProdMarkdown } = await import('../Markdown');
    const { container } = render(<ProdMarkdown slug="guides/quickstart" />);
    const link = container.querySelector('a[href^="/obrian/"]');
    expect(link).not.toBeNull();
    expect(link?.getAttribute('href')).toContain('/obrian/docs/');
  });
});
