import { marked } from 'marked';
import type { FC, ReactNode } from 'react';

import { readDoc } from '@/lib/docs';

import type { TocItem } from './OnThisPage';

// markdown emits raw <a href>; internal paths need the production basePath
const BASE = process.env.NODE_ENV === 'production' ? '/obrian' : '';
const prefixInternalLinks = (html: string) =>
  html.replace(/href="\/(?!\/)/g, `href="${BASE}/`);

const decodeEntities = (s: string) =>
  s
    .replace(/&lt;/g, '<')
    .replace(/&gt;/g, '>')
    .replace(/&quot;/g, '"')
    .replace(/&#39;|&apos;/g, "'")
    .replace(/&amp;/g, '&');

const stripMd = (s: string) =>
  decodeEntities(s)
    .replace(/[`*_[\]()]/g, '')
    .trim();

const slugify = (text: string) =>
  stripMd(text)
    .toLowerCase()
    .replace(/&amp;/g, '&')
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-+|-+$/g, '');

const addHeadingIds = (html: string) =>
  html.replace(/<h([1-6])>([\s\S]*?)<\/h\1>/g, (_m, depth, inner) => {
    const text = decodeEntities(inner.replace(/<[^>]+>/g, ''));
    return `<h${depth} id="${slugify(text)}">${inner}</h${depth}>`;
  });

const renderMarkdown = (src: string) =>
  prefixInternalLinks(addHeadingIds(marked.parse(src) as string));

export const getDocToc = (slug: string): TocItem[] =>
  (
    marked.lexer(readDoc(slug)) as {
      type: string;
      depth?: number;
      text?: string;
    }[]
  )
    .filter((t) => t.type === 'heading' && t.depth === 2 && t.text)
    .map((t) => ({ id: slugify(t.text!), label: stripMd(t.text!) }));

interface MarkdownProps {
  slug: string;
  /** React nodes injected where the markdown has `<!-- component:Name -->`. */
  components?: Record<string, ReactNode>;
}

const Markdown: FC<MarkdownProps> = ({ slug, components = {} }) => {
  const src = readDoc(slug);
  const parts = src.split(/<!--\s*component:(\w+)\s*-->/);
  return (
    <>
      {parts.map((part, i) =>
        i % 2 === 1 ? (
          <div key={i} className="not-prose">
            {components[part]}
          </div>
        ) : (
          <div
            key={i}
            dangerouslySetInnerHTML={{ __html: renderMarkdown(part) }}
          />
        )
      )}
    </>
  );
};

export default Markdown;
