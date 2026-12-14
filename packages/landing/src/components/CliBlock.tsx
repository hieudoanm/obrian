'use client';

import { useState } from 'react';
import type { FC } from 'react';
import { PiCheck, PiCopy } from 'react-icons/pi';

interface CliBlockProps {
  lines: string[];
  label?: string;
}

const CliBlock: FC<CliBlockProps> = ({ lines, label }) => {
  const [copied, setCopied] = useState(false);
  const text = lines.join('\n');

  const copy = async () => {
    await navigator.clipboard.writeText(text);
    setCopied(true);
    setTimeout(() => setCopied(false), 1500);
  };

  return (
    <div className="border-base-300 bg-base-200 overflow-hidden rounded-lg border">
      {label && (
        <div className="border-base-300 flex items-center justify-between border-b px-4 py-2">
          <span className="text-base-content/60 text-xs font-semibold">
            {label}
          </span>
          <button
            type="button"
            onClick={copy}
            className="text-base-content/50 hover:text-primary inline-flex items-center gap-1 text-xs transition-colors"
            aria-label="Copy to clipboard">
            {copied ? (
              <>
                <PiCheck className="h-3.5 w-3.5" /> copied
              </>
            ) : (
              <>
                <PiCopy className="h-3.5 w-3.5" /> copy
              </>
            )}
          </button>
        </div>
      )}
      <pre className="overflow-x-auto px-4 py-3 text-sm">
        <code>{text}</code>
      </pre>
    </div>
  );
};

export default CliBlock;
