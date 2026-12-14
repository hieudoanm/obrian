import { describe, expect, it } from 'vitest';

import { humanParams, primaryScore } from '../leaderboard';
import type { TaskResult } from '../leaderboard';

const split = (ba: number) => ({
  accuracy: ba,
  balanced_accuracy: ba,
  n_splits: 5,
});

describe('primaryScore', () => {
  it('prefers cross-subject over within-subject', () => {
    const t: TaskResult = {
      splits: {
        'cross-subject': split(0.8),
        'within-subject': split(0.6),
      },
      n_samples: 100,
      embedding_dim: 768,
      error: null,
    };
    expect(primaryScore(t)).toBe(0.8);
  });

  it('falls back to within-subject', () => {
    const t: TaskResult = {
      splits: { 'within-subject': split(0.55) },
      n_samples: 100,
      embedding_dim: null,
      error: null,
    };
    expect(primaryScore(t)).toBe(0.55);
  });

  it('returns null on error or missing splits', () => {
    expect(
      primaryScore({
        splits: {},
        n_samples: 0,
        embedding_dim: null,
        error: 'boom',
      })
    ).toBeNull();
    expect(primaryScore(undefined)).toBeNull();
  });
});

describe('humanParams', () => {
  it('formats parameter counts', () => {
    expect(humanParams(86000000)).toBe('86.0M');
    expect(humanParams(4_539_596)).toBe('4.5M');
    expect(humanParams(1500)).toBe('2K');
    expect(humanParams(900)).toBe('900');
    expect(humanParams(2_000_000_000)).toBe('2.0B');
  });

  it('handles missing values', () => {
    expect(humanParams(null)).toBe('—');
    expect(humanParams(undefined)).toBe('—');
    expect(humanParams(NaN)).toBe('—');
  });
});
