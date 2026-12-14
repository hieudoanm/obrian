import { fireEvent, render, screen } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import CliBlock from '../CliBlock';

describe('CliBlock', () => {
  beforeEach(() => {
    Object.assign(navigator, {
      clipboard: { writeText: vi.fn().mockResolvedValue(undefined) },
    });
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  it('renders the command lines', () => {
    render(<CliBlock lines={['$ obrian version', 'obrian 0.1.0']} />);
    expect(screen.getByText(/obrian version/)).toBeInTheDocument();
  });

  it('copies the joined lines to the clipboard', async () => {
    render(
      <CliBlock label="terminal" lines={['$ obrian ps', '$ obrian rm x']} />
    );
    fireEvent.click(screen.getByRole('button', { name: /copy to clipboard/i }));
    expect(navigator.clipboard.writeText).toHaveBeenCalledWith(
      '$ obrian ps\n$ obrian rm x'
    );
    expect(await screen.findByText(/copied/)).toBeInTheDocument();
  });

  it('hides the copy button when no label is given', () => {
    render(<CliBlock lines={['plain']} />);
    expect(
      screen.queryByRole('button', { name: /copy to clipboard/i })
    ).not.toBeInTheDocument();
  });

  it('resets the copied label after the timeout', async () => {
    render(<CliBlock label="terminal" lines={['x']} />);
    fireEvent.click(screen.getByRole('button', { name: /copy to clipboard/i }));
    expect(await screen.findByText(/copied/)).toBeInTheDocument();
    await new Promise((r) => setTimeout(r, 1600));
    expect(screen.getByText('copy')).toBeInTheDocument();
  });
});
