'use client';

import Link from 'next/link';
import { usePathname } from 'next/navigation';
import type { FC } from 'react';

import { DOCS_NAV } from './nav';

const NAV = DOCS_NAV;

const DocsNav: FC = () => {
  const pathname = usePathname();
  return (
    <nav aria-label="Docs" className="text-sm">
      {NAV.map((g) => (
        <div key={g.group} className="mb-6">
          <h2 className="text-base-content/50 m-0 mb-2 text-xs font-semibold tracking-wider uppercase">
            {g.group}
          </h2>
          <ul className="m-0 list-none space-y-0.5 p-0">
            {g.items.map((i) => {
              const active =
                pathname === i.href || pathname === i.href.slice(0, -1);
              return (
                <li key={i.href}>
                  <Link
                    href={i.href}
                    className={`block rounded px-2 py-1 transition-colors ${
                      active
                        ? 'text-primary bg-base-200 font-semibold'
                        : 'text-base-content/60 hover:text-base-content hover:bg-base-200/60'
                    }`}>
                    {i.label}
                  </Link>
                </li>
              );
            })}
          </ul>
        </div>
      ))}
    </nav>
  );
};

export default DocsNav;
