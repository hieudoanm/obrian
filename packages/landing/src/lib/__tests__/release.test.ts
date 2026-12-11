import { readFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { describe, expect, it } from 'vitest';

import {
  INSTALL_COMMAND,
  LATEST_TAG,
  PYPI_NOTICE,
  RELEASE_VERSION,
  SDIST_NAME,
  TARBALL_URL,
  WHEEL_NAME,
} from '../release';

const repoRoot = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  '../../../../..'
);
const pyproject = readFileSync(
  path.join(repoRoot, 'packages/python/pyproject.toml'),
  'utf8'
);

describe('release constants', () => {
  it('tracks the canonical package version', () => {
    const match = pyproject.match(/^version\s*=\s*"([^"]+)"/m);
    expect(match?.[1]).toBeDefined();
    expect(RELEASE_VERSION).toBe(match?.[1]);
  });

  it('installs from the rolling GitHub release tarball, not PyPI', () => {
    expect(TARBALL_URL).toBe(
      `https://github.com/hieudoanm/obrian/releases/download/${LATEST_TAG}/obrian.tar.gz`
    );
    expect(INSTALL_COMMAND).toContain(TARBALL_URL);
    expect(INSTALL_COMMAND.startsWith('uv tool install')).toBe(true);
    expect(PYPI_NOTICE.toLowerCase()).toContain('not published on pypi');
  });

  it('uses canonical versioned asset names', () => {
    expect(WHEEL_NAME).toBe(`obrian-${RELEASE_VERSION}-py3-none-any.whl`);
    expect(SDIST_NAME).toBe(`obrian-${RELEASE_VERSION}.tar.gz`);
  });

  it('no public page advertises a bare PyPI install', () => {
    const pages = [
      'src/app/page.tsx',
      'src/app/downloads/page.tsx',
      'src/app/models/page.tsx',
    ];
    for (const page of pages) {
      const text = readFileSync(
        path.join(repoRoot, 'packages/landing', page),
        'utf8'
      );
      for (const line of text.split('\n')) {
        if (/(?:uv tool install|pip install|uv add)\s+'?obrian/.test(line)) {
          expect(line).toContain(' @ ');
        }
      }
    }
    // the homepage routes to /downloads, which renders INSTALL_COMMAND
    const home = readFileSync(
      path.join(repoRoot, 'packages/landing/src/app/page.tsx'),
      'utf8'
    );
    expect(home).toContain('/downloads/');
    const downloads = readFileSync(
      path.join(repoRoot, 'packages/landing/src/app/downloads/page.tsx'),
      'utf8'
    );
    expect(downloads).toContain('INSTALL_COMMAND');
  });
});
