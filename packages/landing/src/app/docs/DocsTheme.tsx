'use client';

import { useEffect } from 'react';
import type { FC } from 'react';

// Docs pages are dark-only (no toggle): force obr-dark while mounted and
// restore obr-light on leave.
const DocsTheme: FC = () => {
  useEffect(() => {
    const el = document.documentElement;
    const prev = el.dataset.theme;
    el.dataset.theme = 'obr-dark';
    return () => {
      el.dataset.theme = prev || 'obr-light';
    };
  }, []);
  return null;
};

export default DocsTheme;
