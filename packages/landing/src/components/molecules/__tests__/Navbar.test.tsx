import { fireEvent, render, screen } from '@testing-library/react';
import { describe, expect, it } from 'vitest';
import Navbar from '../Navbar';

const links = [
  { label: 'Downloads', href: '/downloads' },
  { label: 'Docs', href: 'https://example.com/docs' },
];

const groups = [
  {
    label: 'Guides',
    items: [
      { label: 'Install', href: '/docs/install/' },
      { label: 'Formats', href: '/docs/reference/formats/' },
    ],
  },
];

describe('Navbar', () => {
  it('renders the logo, links and GitHub link', () => {
    render(
      <Navbar
        logoSrc="/logo.svg"
        links={links}
        githubUrl="https://github.com/x"
      />
    );
    expect(document.querySelector('img')).toHaveAttribute('src', '/logo.svg');
    // desktop text nav + mobile icon nav both render in jsdom
    expect(
      screen.getAllByRole('link', { name: 'Downloads' })[0]
    ).toHaveAttribute('href', '/downloads');
    expect(screen.getAllByRole('link', { name: 'Docs' })[0]).toHaveAttribute(
      'href',
      'https://example.com/docs'
    );
    expect(screen.getAllByRole('link', { name: 'GitHub' })[0]).toHaveAttribute(
      'href',
      'https://github.com/x'
    );
  });

  it('renders icon-only links with labels in the mobile nav', () => {
    render(<Navbar links={links} githubUrl="https://github.com/x" />);
    const mobile = screen.getByRole('navigation', { name: 'Mobile' });
    const iconLinks = mobile.querySelectorAll('a');
    expect(iconLinks.length).toBe(3); // GitHub + 2 links
    expect(
      mobile.querySelector('a[aria-label="Downloads"]')
    ).toBeInTheDocument();
    expect(mobile.querySelector('a[aria-label="Docs"]')).toHaveAttribute(
      'title',
      'Docs'
    );
  });

  it('falls back to a generic icon for unmapped mobile labels', () => {
    render(
      <Navbar
        links={[{ label: 'Custom', href: '/custom' }]}
        githubUrl="https://github.com/x"
      />
    );
    const mobile = screen.getByRole('navigation', { name: 'Mobile' });
    expect(mobile.querySelector('a[aria-label="Custom"]')).toBeInTheDocument();
  });

  it('renders without a logo', () => {
    render(<Navbar links={links} githubUrl="https://github.com/x" />);
    expect(document.querySelector('img')).toBeNull();
  });

  it('toggles a dropdown group open and closed', () => {
    render(
      <Navbar links={links} groups={groups} githubUrl="https://github.com/x" />
    );
    const toggle = screen.getByRole('button', { name: /Guides/ });
    expect(toggle).toHaveAttribute('aria-expanded', 'false');
    fireEvent.click(toggle);
    expect(toggle).toHaveAttribute('aria-expanded', 'true');
    expect(screen.getByRole('link', { name: 'Install' })).toBeInTheDocument();
    fireEvent.click(toggle);
    expect(
      screen.queryByRole('link', { name: 'Install' })
    ).not.toBeInTheDocument();
  });

  it('closes the dropdown after navigating', () => {
    render(
      <Navbar links={links} groups={groups} githubUrl="https://github.com/x" />
    );
    fireEvent.click(screen.getByRole('button', { name: /Guides/ }));
    fireEvent.click(screen.getByRole('link', { name: 'Formats' }));
    expect(
      screen.queryByRole('link', { name: 'Formats' })
    ).not.toBeInTheDocument();
  });
});
