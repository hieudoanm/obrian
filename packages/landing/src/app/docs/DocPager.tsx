'use client';

import Link from 'next/link';
import { usePathname } from 'next/navigation';
import type { FC } from 'react';

import { DOCS_PAGES } from './nav';

const DocPager: FC = () => {
  const pathname = usePathname();
  const idx = DOCS_PAGES.findIndex(
    (p) => pathname === p.href || pathname === p.href.slice(0, -1)
  );
  if (idx === -1) return null;
  const prev = DOCS_PAGES[idx - 1];
  const next = DOCS_PAGES[idx + 1];
  if (!prev && !next) return null;

  return (
    <nav
      aria-label="Docs pagination"
      className="border-base-300 not-prose mt-12 flex items-stretch justify-between gap-4 border-t pt-6">
      {prev ? (
        <Link
          href={prev.href}
          className="group border-base-300 hover:border-primary flex-1 rounded-lg border px-4 py-3 transition-colors">
          <span className="text-base-content/50 block text-xs">← Previous</span>
          <span className="text-base-content group-hover:text-primary text-sm font-semibold">
            {prev.label}
          </span>
        </Link>
      ) : (
        <span className="flex-1" />
      )}
      {next ? (
        <Link
          href={next.href}
          className="group border-base-300 hover:border-primary flex-1 rounded-lg border px-4 py-3 text-right transition-colors">
          <span className="text-base-content/50 block text-xs">Next →</span>
          <span className="text-base-content group-hover:text-primary text-sm font-semibold">
            {next.label}
          </span>
        </Link>
      ) : (
        <span className="flex-1" />
      )}
    </nav>
  );
};

export default DocPager;
