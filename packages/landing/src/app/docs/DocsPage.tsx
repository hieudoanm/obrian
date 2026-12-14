import type { FC, ReactNode } from 'react';

import DocPager from './DocPager';
import OnThisPage from './OnThisPage';
import type { TocItem } from './OnThisPage';

interface DocsPageProps {
  title: string;
  intro?: ReactNode;
  toc: TocItem[];
  children: ReactNode;
}

const DocsPage: FC<DocsPageProps> = ({ title, intro, toc, children }) => (
  <div className="grid gap-x-10 xl:grid-cols-[minmax(0,1fr)_200px]">
    <article className="prose prose-lg max-w-none">
      <h1>{title}</h1>
      {intro}
      {children}
      <DocPager />
    </article>
    <aside className="hidden xl:block">
      <div className="sticky top-24">
        <OnThisPage items={toc} />
      </div>
    </aside>
  </div>
);

export default DocsPage;
