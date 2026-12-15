import type { Metadata } from 'next';
import type { FC } from 'react';

import data from '@/data/leaderboard.json';
import type { LeaderboardData } from '@/lib/leaderboard';

import LeaderboardBrowser from './LeaderboardBrowser';

export const metadata: Metadata = {
  title: 'Leaderboard',
  description:
    'OBrian model leaderboard — frozen-embedding linear-probe benchmark across brain foundation models and public datasets.',
  alternates: { canonical: '/leaderboard/' },
};

const Leaderboard: FC = () => {
  const board = data as LeaderboardData;
  const generated = board.generated_at.startsWith('1970')
    ? null
    : new Date(board.generated_at).toLocaleDateString('en-US', {
        year: 'numeric',
        month: 'short',
        day: 'numeric',
      });
  return (
    <main className="mx-auto w-full max-w-6xl px-5 pt-20 pb-16">
      <h1 className="text-base-content m-0 mb-4 text-3xl leading-tight font-bold tracking-tight text-balance md:text-4xl">
        Leaderboard
      </h1>
      <p className="text-base-content/60 mb-2 max-w-2xl text-sm leading-relaxed">
        Frozen-embedding linear-probe evaluation: each model&apos;s
        <code> encode()</code> embeddings are scored with a logistic-regression
        probe (cross-subject grouped splits preferred, within-subject fallback).
        Scores are balanced accuracy (%).
      </p>
      <p className="text-base-content/40 mb-8 text-xs">
        {generated
          ? `Generated ${generated} · obrian ${board.obrian_version} · ${board.device}`
          : 'Awaiting first CI benchmark run'}
      </p>
      <LeaderboardBrowser data={board} />
    </main>
  );
};

export default Leaderboard;
