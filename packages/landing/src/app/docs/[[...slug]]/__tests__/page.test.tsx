import { render, screen } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';
import DocsCatchAll, { generateMetadata, generateStaticParams } from '../page';

const notFoundMock = vi.fn(() => {
  throw new Error('NEXT_NOT_FOUND');
});

vi.mock('next/navigation', () => ({
  notFound: () => notFoundMock(),
  usePathname: () => '/docs/',
}));

vi.mock('next/link', () => ({
  default: ({
    href,
    children,
    ...rest
  }: {
    href: string;
    children: React.ReactNode;
  }) => (
    <a href={href} {...rest}>
      {children}
    </a>
  ),
}));

const params = (slug?: string[]) => Promise.resolve({ slug });

describe('generateStaticParams', () => {
  it('returns a param set for every doc page', () => {
    const sets = generateStaticParams();
    expect(sets.length).toBeGreaterThan(0);
    expect(sets.some((s) => s.slug.length === 0)).toBe(true);
    expect(sets.some((s) => s.slug.join('/') === 'interfaces/cli')).toBe(true);
    expect(
      sets.some((s) => s.slug.join('/') === 'examples/braindecode/bendr')
    ).toBe(true);
  });
});

describe('generateMetadata', () => {
  it('returns title, description and canonical for a known doc', async () => {
    const meta = await generateMetadata({
      params: params(['interfaces', 'cli']),
    });
    expect(meta.title).toBe('CLI reference');
    expect(meta.description).toBeTruthy();
    expect(meta.alternates?.canonical).toBe('/docs/interfaces/cli/');
  });

  it('handles the index slug', async () => {
    const meta = await generateMetadata({ params: params([]) });
    expect(meta.title).toBe('Docs');
    expect(meta.alternates?.canonical).toBe('/docs/');
  });

  it('returns empty metadata for an unknown slug', async () => {
    const meta = await generateMetadata({ params: params(['nope']) });
    expect(meta.title).toBeUndefined();
  });
});

describe('DocsCatchAll', () => {
  it('renders the docs index with guide cards', async () => {
    render(await DocsCatchAll({ params: params([]) }));
    expect(
      screen.getByRole('heading', { name: 'Documentation' })
    ).toBeInTheDocument();
    expect(
      screen.getByRole('heading', { name: 'Quickstart' })
    ).toBeInTheDocument();
    expect(
      screen.getByRole('heading', { name: 'CLI reference' })
    ).toBeInTheDocument();
  });

  it('renders a section page with title and content', async () => {
    render(await DocsCatchAll({ params: params(['guides', 'quickstart']) }));
    expect(
      screen.getByRole('heading', { name: 'Quickstart' })
    ).toBeInTheDocument();
    expect(screen.getByText(/three commands/i)).toBeInTheDocument();
  });

  it('renders a nested example page', async () => {
    render(
      await DocsCatchAll({
        params: params(['examples', 'braindecode', 'bendr']),
      })
    );
    expect(
      screen.getByRole('heading', { name: 'BENDR — EEG' })
    ).toBeInTheDocument();
  });

  it('calls notFound for an unknown slug', async () => {
    await expect(
      DocsCatchAll({ params: params(['does-not-exist']) })
    ).rejects.toThrow('NEXT_NOT_FOUND');
    expect(notFoundMock).toHaveBeenCalled();
  });
});
