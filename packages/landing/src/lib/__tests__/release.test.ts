import { readFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { describe, expect, it } from 'vitest';

import {
  GITHUB,
  INSTALL_COMMAND,
  PIP_COMMAND,
  PYPI,
  RELEASE_VERSION,
} from '../release';

const repoRoot = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  '../../../../..'
);
const pyproject = readFileSync(
  path.join(repoRoot, 'packages/libs/obrian/pyproject.toml'),
  'utf8'
);

describe('release constants', () => {
  it('tracks the canonical package version', () => {
    const match = pyproject.match(/^version\s*=\s*"([^"]+)"/m);
    expect(match?.[1]).toBeDefined();
    expect(RELEASE_VERSION).toBe(match?.[1]);
  });

  it('installs from PyPI, not GitHub release assets', () => {
    expect(INSTALL_COMMAND).toBe(
      "uv tool install 'obrian[hf,models,braindecode]'"
    );
    expect(PIP_COMMAND).toBe("pip install 'obrian[hf,models,braindecode]'");
    expect(PYPI).toBe('https://pypi.org/project/obrian');
  });

  it('no public page or doc points at GitHub release asset URLs', () => {
    const files = [
      'src/app/page.tsx',
      'src/app/downloads/page.tsx',
      'src/app/models/page.tsx',
      'src/app/docs/[[...slug]]/page.tsx',
      'public/llms.txt',
    ];
    for (const file of files) {
      const text = readFileSync(
        path.join(repoRoot, 'packages/landing', file),
        'utf8'
      );
      expect(text).not.toContain('releases/download');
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
    expect(GITHUB).toBe('https://github.com/hieudoanm/obrian');
  });
});
