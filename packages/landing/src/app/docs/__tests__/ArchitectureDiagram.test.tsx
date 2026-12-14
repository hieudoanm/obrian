import { render } from '@testing-library/react';
import { describe, expect, it } from 'vitest';
import ArchitectureDiagram from '../ArchitectureDiagram';

describe('ArchitectureDiagram', () => {
  it('renders an accessible SVG diagram', () => {
    const { container } = render(<ArchitectureDiagram />);
    const svg = container.querySelector('svg');
    expect(svg).not.toBeNull();
    expect(svg).toHaveAttribute('role', 'img');
    expect(container.querySelectorAll('text').length).toBeGreaterThan(5);
  });
});
