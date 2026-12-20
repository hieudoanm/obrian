import { readdirSync, readFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { describe, expect, it } from 'vitest';
import YAML from 'yaml';

import { GENERATED_MODELS } from '../models.generated';

const repoRoot = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  '../../../../..'
);
const manifestsDir = path.join(
  repoRoot,
  'packages/libs/obrian/src/obrian/manifests'
);

interface Manifest {
  id: string;
  name: string;
  provider?: string;
  status?: string;
  description?: string;
  modalities?: string[];
  published_modalities?: string[];
  verification?: Record<string, unknown>;
  license?: Record<string, string>;
  source?: Record<string, string>;
  architecture?: {
    params?: number | string;
    params_encoder?: number | string;
  };
}

const yamlFiles = (dir: string): string[] =>
  readdirSync(dir, { withFileTypes: true }).flatMap((entry) =>
    entry.isDirectory()
      ? yamlFiles(path.join(dir, entry.name))
      : entry.name.endsWith('.yaml')
        ? [path.join(dir, entry.name)]
        : []
  );

const manifests = yamlFiles(manifestsDir).map(
  (file) => YAML.parse(readFileSync(file, 'utf8')) as Manifest
);

describe('generated model catalogue', () => {
  it('contains exactly the canonical manifests', () => {
    expect(GENERATED_MODELS.map((m) => m.id).sort()).toEqual(
      manifests.map((m) => m.id).sort()
    );
  });

  it.each(manifests.map((m) => [m.id, m] as const))(
    'matches manifest fields for %s',
    (id, manifest) => {
      const generated = GENERATED_MODELS.find((m) => m.id === id);
      expect(generated).toBeDefined();
      expect(generated?.name).toBe(manifest.name);
      expect(generated?.provider).toBe(manifest.provider ?? 'unknown');
      expect(generated?.status).toBe(manifest.status ?? 'experimental');
      expect(generated?.modalities).toEqual(manifest.modalities ?? []);
      expect(generated?.publishedModalities).toEqual(
        manifest.published_modalities?.length
          ? manifest.published_modalities
          : (manifest.modalities ?? [])
      );
      expect(generated?.verification).toEqual(manifest.verification ?? {});
      expect(generated?.license).toEqual(
        manifest.license ?? { code: 'unknown', weights: 'unknown' }
      );
      expect(generated?.upstream).toBe(
        manifest.source?.model_hub ?? manifest.source?.repository ?? ''
      );
    }
  );

  it('never claims an inference-verified modality the manifest leaves unverified', () => {
    for (const model of GENERATED_MODELS) {
      for (const [modality, verification] of Object.entries(
        model.verification ?? {}
      )) {
        if (verification.inference_verified) {
          expect(verification.hardware_verified.length).toBeGreaterThan(0);
          expect(model.modalities).toContain(modality);
        }
      }
    }
  });

  it('flags published-but-unimplemented modalities separately', () => {
    const brainomniBase = GENERATED_MODELS.find(
      (m) => m.id === 'brainomni-base'
    );
    expect(brainomniBase?.modalities).toEqual(['eeg']);
    expect(brainomniBase?.publishedModalities).toEqual(['eeg', 'meg']);
    expect(brainomniBase?.verification?.meg?.inference_verified).toBe(false);
  });

  it('exposes numeric params and a params label for the Params sort', () => {
    const withParams = GENERATED_MODELS.filter(
      (m) => typeof m.params === 'number' && m.params > 0
    );
    expect(withParams.length).toBeGreaterThan(0);

    for (const manifest of manifests) {
      const declared =
        manifest.architecture?.params ?? manifest.architecture?.params_encoder;
      const generated = GENERATED_MODELS.find((m) => m.id === manifest.id);
      if (declared === undefined) {
        expect(generated?.params).toBeNull();
        continue;
      }
      // YAML 1.2 reads `3_440_000` as a string; the generator must still
      // emit a real number so sorting is not silently a no-op.
      expect(generated?.params).toBe(
        Number(String(declared).replace(/_/g, ''))
      );
      expect(generated?.specs.some((spec) => /params$/.test(spec))).toBe(true);
    }
  });
});
