import { render } from '@testing-library/react';
import { describe, expect, it } from 'vitest';
import DocsTheme from '../DocsTheme';

describe('DocsTheme', () => {
  it('forces obr-dark while mounted and restores on unmount', () => {
    document.documentElement.dataset.theme = 'obr-light';
    const { unmount } = render(<DocsTheme />);
    expect(document.documentElement.dataset.theme).toBe('obr-dark');
    unmount();
    expect(document.documentElement.dataset.theme).toBe('obr-light');
  });
});
