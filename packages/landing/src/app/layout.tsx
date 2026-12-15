import type { Metadata } from 'next';
import { Inter } from 'next/font/google';
import type { FC, ReactNode } from 'react';
import Footer from '@/components/molecules/Footer';
import Navbar from '@/components/molecules/Navbar';
import './globals.css';

const inter = Inter({ subsets: ['latin'] });

const GITHUB = 'https://github.com/hieudoanm/obrian';
const BASE = process.env.NODE_ENV === 'production' ? '/obrian' : '';
const LOGO =
  process.env.NODE_ENV === 'production' ? '/obrian/logo.svg' : '/logo.svg';

const NAV_LINKS = [
  { label: 'Downloads', href: '/downloads/' },
  { label: 'Models', href: '/models/' },
  { label: 'Leaderboard', href: '/leaderboard/' },
  { label: 'Docs', href: '/docs/' },
];

const DESCRIPTION =
  'OBrian — the omni runtime for open brain foundation models. The Ollama experience for EEG, MEG, iEEG, fMRI and fNIRS. One CLI, one REST API, one SDK.';

export const metadata: Metadata = {
  metadataBase: new URL('https://hieudoanm.github.io/obrian/'),
  title: {
    default: 'OBrian — the omni runtime for open brain foundation models',
    template: '%s — OBrian',
  },
  description: DESCRIPTION,
  keywords: [
    'brain foundation model',
    'EEG',
    'MEG',
    'iEEG',
    'fMRI',
    'fNIRS',
    'neuroscience',
    'Universal Brain',
    'local inference',
    'Python',
  ],
  authors: [
    {
      name: 'hieudoan',
      url: 'https://github.com/hieudoanm/obrian',
    },
  ],
  category: 'science',
  formatDetection: { email: false, telephone: false, address: false },
  openGraph: {
    siteName: 'OBrian',
    type: 'website',
    title: 'OBrian — multiple brain foundation models',
    description: DESCRIPTION,
    url: 'https://hieudoanm.github.io/obrian/',
    images: [`${BASE}/og.png`],
  },
  twitter: { card: 'summary_large_image', images: [`${BASE}/og.png`] },
  icons: {
    icon: [
      { url: `${BASE}/favicon.svg`, type: 'image/svg+xml' },
      { url: `${BASE}/favicon.ico`, sizes: 'any' },
    ],
  },
};

const JSON_LD = {
  '@context': 'https://schema.org',
  '@graph': [
    {
      '@type': 'WebSite',
      name: 'OBrian',
      url: 'https://hieudoanm.github.io/obrian/',
      description: DESCRIPTION,
    },
    {
      '@type': 'SoftwareApplication',
      name: 'OBrian',
      applicationCategory: 'ScientificApplication',
      description: DESCRIPTION,
      url: 'https://hieudoanm.github.io/obrian/',
      codeRepository: GITHUB,
      offers: { '@type': 'Offer', price: '0', priceCurrency: 'USD' },
    },
  ],
};

interface RootLayoutProps {
  children: ReactNode;
}

const RootLayout: FC<RootLayoutProps> = ({ children }) => (
  <html
    lang="en"
    data-theme="obr-light"
    suppressHydrationWarning
    className={`scroll-smooth antialiased motion-reduce:scroll-auto ${inter.className}`}>
    <body className="bg-base-100 text-base-content m-0 leading-relaxed">
      <script
        type="application/ld+json"
        dangerouslySetInnerHTML={{ __html: JSON.stringify(JSON_LD) }}
      />
      <Navbar logoSrc={LOGO} links={NAV_LINKS} githubUrl={GITHUB} />
      {children}
      <Footer
        name="obrian"
        tagline="multiple brain foundation models"
        githubUrl={GITHUB}
      />
    </body>
  </html>
);

export default RootLayout;
