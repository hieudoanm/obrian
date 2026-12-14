/** Types mirroring obrian's leaderboard.json schema (obrian-leaderboard/1). */

export interface SplitMetrics {
  accuracy: number;
  balanced_accuracy: number;
  n_splits: number;
}

export interface TaskResult {
  splits: Record<string, SplitMetrics>;
  n_samples: number;
  embedding_dim: number | null;
  error: string | null;
}

export interface ModelEntry {
  params: number | null;
  checkpoint: string | null;
  tasks: Record<string, TaskResult>;
}

export interface TaskMeta {
  modality: string;
  n_samples: number;
  n_classes: number;
}

export interface OverallRank {
  model: string;
  avg_rank: number;
  top5_count: number;
  n_tasks_ranked: number;
}

export interface LeaderboardData {
  schema: string;
  generated_at: string;
  obrian_version: string;
  device: string;
  tasks: Record<string, TaskMeta>;
  /** Task ids whose dataset loader failed, mapped to the error message. */
  task_errors?: Record<string, string>;
  models: Record<string, ModelEntry>;
  rankings: {
    tasks: Record<string, Record<string, number>>;
    overall: OverallRank[];
  };
}

/** Primary score for a task result: cross-subject balanced accuracy, else within-subject. */
export const primaryScore = (t: TaskResult | undefined): number | null => {
  if (!t || t.error) return null;
  const cs = t.splits['cross-subject'];
  if (cs) return cs.balanced_accuracy;
  const ws = t.splits['within-subject'];
  return ws ? ws.balanced_accuracy : null;
};

export const humanParams = (n: number | null | undefined): string => {
  if (typeof n !== 'number' || !Number.isFinite(n)) return '—';
  if (n >= 1e9) return `${(n / 1e9).toFixed(1)}B`;
  if (n >= 1e6) return `${(n / 1e6).toFixed(1)}M`;
  if (n >= 1e3) return `${(n / 1e3).toFixed(0)}K`;
  return String(n);
};
