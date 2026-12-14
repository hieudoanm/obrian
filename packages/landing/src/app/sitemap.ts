import type { MetadataRoute } from 'next';

import { getDocSlugs } from '@/lib/docs';

export const dynamic = 'force-static';

const SITE_URL = 'https://hieudoanm.github.io/obrian/';

const sitemap = (): MetadataRoute.Sitemap => [
  { url: `${SITE_URL}`, changeFrequency: 'weekly', priority: 1 },
  { url: `${SITE_URL}downloads/`, changeFrequency: 'weekly', priority: 0.8 },
  { url: `${SITE_URL}models/`, changeFrequency: 'weekly', priority: 0.8 },
  { url: `${SITE_URL}leaderboard/`, changeFrequency: 'weekly', priority: 0.7 },
  ...getDocSlugs().map((slug) => ({
    url: slug === '' ? `${SITE_URL}docs/` : `${SITE_URL}docs/${slug}/`,
    changeFrequency: 'monthly' as const,
    priority: slug === '' ? 0.9 : 0.7,
  })),
];

export default sitemap;
