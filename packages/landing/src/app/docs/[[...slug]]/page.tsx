import type { Metadata } from 'next';
import Link from 'next/link';
import { notFound } from 'next/navigation';
import type { FC } from 'react';

import { docText, getDocSlugs, readDoc } from '@/lib/docs';

import ArchitectureDiagram from '../ArchitectureDiagram';
import DocPager from '../DocPager';
import DocsPage from '../DocsPage';
import Markdown, { getDocToc } from '../Markdown';
import { DOCS_PAGES } from '../nav';

export function generateStaticParams() {
  return getDocSlugs().map((slug) => ({
    slug: slug === '' ? [] : slug.split('/'),
  }));
}

const slugFor = (slug: string[] = []) => slug.join('/');

const titleFor = (slug: string): string => {
  if (slug === '') return 'Docs';
  const href = `/docs/${slug}/`;
  return DOCS_PAGES.find((p) => p.href === href)?.label ?? slug;
};

const canonicalFor = (slug: string) =>
  slug === '' ? '/docs/' : `/docs/${slug}/`;

export async function generateMetadata({
  params,
}: {
  params: Promise<{ slug?: string[] }>;
}): Promise<Metadata> {
  const { slug = [] } = await params;
  const key = slugFor(slug);
  if (!getDocSlugs().includes(key)) return {};
  const description = docText(readDoc(key)).slice(0, 160);
  return {
    title: titleFor(key),
    description,
    alternates: { canonical: canonicalFor(key) },
  };
}

const SECTIONS: { href: string; title: string; blurb: string }[] = [
  {
    href: '/docs/guides/quickstart/',
    title: 'Quickstart',
    blurb:
      'Install obrian, pull a model, run your first encoding in under a minute.',
  },
  {
    href: '/docs/interfaces/cli/',
    title: 'CLI reference',
    blurb:
      'Every obrian command: search, pull, run, serve — flags, JSON output, exit codes.',
  },
  {
    href: '/docs/interfaces/sdk/',
    title: 'Python SDK',
    blurb:
      'BrainRuntime for in-process inference, BrainClient for the REST API.',
  },
  {
    href: '/docs/interfaces/api/',
    title: 'REST API',
    blurb:
      'The local HTTP server: models, load/unload, encode — request and response schemas.',
  },
  {
    href: '/docs/reference/models/',
    title: 'Models & adapters',
    blurb:
      'The YAML registry, manifest schema, adapter contract and the model catalog.',
  },
  {
    href: '/docs/reference/formats/',
    title: 'Recording formats',
    blurb:
      'Supported file formats, channel selection and what loaders extract.',
  },
  {
    href: '/docs/reference/provenance/',
    title: 'Provenance',
    blurb: 'The reproducibility record attached to every encode.',
  },
  {
    href: '/docs/reference/config/',
    title: 'Configuration',
    blurb: '~/.obrian layout, environment variables and device selection.',
  },
  {
    href: '/docs/reference/errors/',
    title: 'Errors',
    blurb: 'Typed exceptions, HTTP status mapping and troubleshooting.',
  },
];

const Guides: FC = () => (
  <div className="grid gap-4 sm:grid-cols-2">
    {SECTIONS.map((s) => (
      <Link
        key={s.href}
        href={s.href}
        className="group border-base-300 hover:border-primary rounded-box border p-5 transition-colors">
        <h3 className="text-base-content group-hover:text-primary m-0 text-base font-semibold">
          {s.title}
        </h3>
        <p className="text-base-content/60 m-0 mt-1 text-sm">{s.blurb}</p>
      </Link>
    ))}
  </div>
);

const DocsCatchAll: FC<{ params: Promise<{ slug?: string[] }> }> = async ({
  params,
}) => {
  const { slug = [] } = await params;
  const key = slugFor(slug);
  if (!getDocSlugs().includes(key)) notFound();

  if (key === '') {
    return (
      <article className="prose prose-lg max-w-none">
        <h1>Documentation</h1>
        <Markdown
          slug=""
          components={{
            Guides: <Guides />,
            ArchitectureDiagram: <ArchitectureDiagram />,
          }}
        />
        <DocPager />
      </article>
    );
  }

  return (
    <DocsPage title={titleFor(key)} toc={getDocToc(key)}>
      <Markdown slug={key} />
    </DocsPage>
  );
};

export default DocsCatchAll;
