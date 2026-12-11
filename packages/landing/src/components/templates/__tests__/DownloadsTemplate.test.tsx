import { fireEvent, render, screen } from '@testing-library/react';
import { describe, expect, it } from 'vitest';
import DetailsAutoClose from '../DetailsAutoClose';
import DownloadsTemplate from '../DownloadsTemplate';
import type { DownloadSection } from '../DownloadsTemplate';
import { PiTerminal } from 'react-icons/pi';

const SECTIONS: DownloadSection[] = [
  {
    icon: PiTerminal,
    title: 'CLI',
    cells: [
      {
        name: 'macOS',
        icon: PiTerminal,
        desc: 'Apple Silicon',
        assets: [{ label: 'cli-macos-arm64', href: 'https://x/macos' }],
      },
    ],
  },
  {
    title: 'Untitled',
    cells: [
      {
        name: 'Linux',
        icon: PiTerminal,
        desc: 'x86_64',
        assets: [{ label: 'cli-linux', href: 'https://x/linux' }],
        command: 'curl -fsSL https://x/install.sh | bash',
        guide: '/docs/install',
      },
    ],
    note: <p>note content</p>,
  },
];

describe('DownloadsTemplate', () => {
  it('renders title, tagline and release link', () => {
    render(
      <DownloadsTemplate
        title="Get obrian"
        tagline="one line install"
        releaseUrl="https://github.com/x/releases/latest"
        sections={[]}
      />
    );
    expect(
      screen.getByRole('heading', { name: 'Get obrian' })
    ).toBeInTheDocument();
    expect(screen.getByText('one line install')).toBeInTheDocument();
    expect(
      screen.getByRole('link', { name: 'latest release' })
    ).toHaveAttribute('href', 'https://github.com/x/releases/latest');
  });

  it('renders sections, assets, commands and panels', () => {
    render(
      <DownloadsTemplate
        title="Get obrian"
        sections={SECTIONS}
        panels={[
          {
            title: 'Extras',
            body: <p>extra body</p>,
            command: 'pip install obrian[serve]',
          },
          { title: 'Raw', content: <p>raw content</p> },
        ]}>
        <p>children slot</p>
      </DownloadsTemplate>
    );
    expect(screen.getByText('CLI')).toBeInTheDocument();
    expect(screen.getByText('Untitled')).toBeInTheDocument();
    expect(
      screen.getByRole('link', { name: /cli-macos-arm64/ })
    ).toHaveAttribute('href', 'https://x/macos');
    expect(screen.getByText(/install\.sh/)).toBeInTheDocument();
    expect(
      screen.getByRole('link', { name: /how to install/i })
    ).toHaveAttribute('href', '/docs/install');
    expect(screen.getByText('note content')).toBeInTheDocument();
    expect(screen.getByText('children slot')).toBeInTheDocument();
    expect(screen.getByText('extra body')).toBeInTheDocument();
    expect(screen.getByText('pip install obrian[serve]')).toBeInTheDocument();
    expect(screen.getByText('raw content')).toBeInTheDocument();
  });

  it('merges platform variants behind a dropdown', () => {
    render(
      <DownloadsTemplate
        title="Get obrian"
        sections={[
          {
            title: 'CLI',
            dropdown: true,
            cells: [
              {
                name: 'macOS (arm64)',
                icon: PiTerminal,
                desc: 'Apple Silicon',
                assets: [{ label: 'macos-arm64', href: 'https://x/a' }],
              },
              {
                name: 'macOS (x64)',
                icon: PiTerminal,
                desc: 'Intel',
                assets: [{ label: 'macos-x64', href: 'https://x/b' }],
              },
            ],
          },
        ]}
      />
    );
    expect(screen.getByText('macOS')).toBeInTheDocument();
    expect(screen.getByText('Download')).toBeInTheDocument();
    expect(screen.getByRole('link', { name: /macos-arm64/ })).toHaveAttribute(
      'href',
      'https://x/a'
    );
  });

  it('prefixes variant names when merged cells share asset labels', () => {
    render(
      <DownloadsTemplate
        title="Get obrian"
        sections={[
          {
            title: 'CLI',
            dropdown: true,
            cells: [
              {
                name: 'macOS (arm64)',
                icon: PiTerminal,
                desc: 'Apple Silicon',
                assets: [{ label: 'cli', href: 'https://x/arm' }],
              },
              {
                name: 'macOS (x64)',
                icon: PiTerminal,
                desc: 'Intel',
                assets: [{ label: 'cli', href: 'https://x/x64' }],
              },
              {
                name: 'macOS',
                icon: PiTerminal,
                desc: 'Universal',
                assets: [{ label: 'cli', href: 'https://x/universal' }],
              },
            ],
          },
        ]}
      />
    );
    expect(screen.getByRole('link', { name: 'arm64 cli' })).toHaveAttribute(
      'href',
      'https://x/arm'
    );
    expect(screen.getByRole('link', { name: 'x64 cli' })).toHaveAttribute(
      'href',
      'https://x/x64'
    );
    expect(screen.getByRole('link', { name: 'macOS cli' })).toHaveAttribute(
      'href',
      'https://x/universal'
    );
  });

  it('skips sections whose cells have no assets', () => {
    render(
      <DownloadsTemplate
        title="Get obrian"
        sections={[
          {
            title: 'Empty',
            cells: [
              {
                name: 'Nothing',
                icon: PiTerminal,
                desc: '',
                assets: [],
              },
            ],
          },
        ]}
      />
    );
    expect(screen.queryByText('Empty')).not.toBeInTheDocument();
  });

  it('renders without the main wrapper when main is false', () => {
    const { container } = render(
      <DownloadsTemplate title="T" sections={[]} main={false} />
    );
    expect(container.querySelector('main')).toBeNull();
  });
});

describe('DetailsAutoClose', () => {
  it('closes open details when clicking outside', () => {
    render(
      <DetailsAutoClose>
        <details open data-testid="d">
          <summary>s</summary>
        </details>
      </DetailsAutoClose>
    );
    const d = screen.getByTestId('d');
    expect(d).toHaveAttribute('open');
    fireEvent.click(document.body);
    expect(d).not.toHaveAttribute('open');
  });
});
