import { marked } from 'marked';
import { readdirSync, readFileSync, statSync } from 'node:fs';
import path from 'node:path';

const DOCS_DIR = path.join(process.cwd(), 'docs');

const walk = (dir: string, prefix: string, out: string[]): void => {
  for (const entry of readdirSync(dir)) {
    const full = path.join(dir, entry);
    if (statSync(full).isDirectory()) {
      walk(full, prefix ? `${prefix}/${entry}` : entry, out);
    } else if (entry.endsWith('.md')) {
      out.push(prefix ? `${prefix}/${entry}` : entry);
    }
  }
};

/** `README.md` is the docs index (slug ""); everything else maps 1:1. */
const slugFor = (file: string): string =>
  file === 'README.md' ? '' : file.replace(/\.md$/, '');

export const getDocSlugs = (): string[] => {
  const files: string[] = [];
  walk(DOCS_DIR, '', files);
  return files.map(slugFor).sort();
};

export const readDoc = (slug: string): string =>
  readFileSync(
    path.join(DOCS_DIR, slug === '' ? 'README.md' : `${slug}.md`),
    'utf8'
  );

const ENTITIES: Record<string, string> = {
  '&amp;': '&',
  '&lt;': '<',
  '&gt;': '>',
  '&quot;': '"',
  '&#39;': "'",
  '&nbsp;': ' ',
};

/** Plain text for meta descriptions. */
export const docText = (markdown: string): string =>
  (marked.parse(markdown, { async: false }) as string)
    .replace(/<script[\s\S]*?<\/script>/g, ' ')
    .replace(/<style[\s\S]*?<\/style>/g, ' ')
    .replace(/<[^>]+>/g, ' ')
    .replace(/&(?:amp|lt|gt|quot|#39|nbsp);/g, (e) => ENTITIES[e] ?? e)
    .replace(/\s+/g, ' ')
    .trim();
