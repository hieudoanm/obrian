'use client';

import { useEffect, useState } from 'react';
import type { FC } from 'react';

export interface TocItem {
  id: string;
  label: string;
}

const OnThisPage: FC<{ items: TocItem[] }> = ({ items }) => {
  const [active, setActive] = useState(items[0]?.id ?? '');

  useEffect(() => {
    const observer = new IntersectionObserver(
      (entries) => {
        for (const e of entries) {
          if (e.isIntersecting) setActive(e.target.id);
        }
      },
      { rootMargin: '-80px 0px -70% 0px' }
    );
    for (const item of items) {
      const el = document.getElementById(item.id);
      if (el) observer.observe(el);
    }
    return () => observer.disconnect();
  }, [items]);

  return (
    <nav aria-label="On this page" className="text-sm">
      <h2 className="text-base-content/50 m-0 mb-3 text-xs font-semibold tracking-wider uppercase">
        On this page
      </h2>
      <ul className="m-0 list-none space-y-1 p-0">
        {items.map((item) => (
          <li key={item.id}>
            <a
              href={`#${item.id}`}
              className={`block rounded px-2 py-1 transition-colors ${
                active === item.id
                  ? 'text-primary font-semibold'
                  : 'text-base-content/60 hover:text-base-content'
              }`}>
              {item.label}
            </a>
          </li>
        ))}
      </ul>
    </nav>
  );
};

export default OnThisPage;
