import React from 'react';

interface ChordDialProps {
  chordSymbol: string;
  eyebrow: string;
  subtitle: string;
  active?: boolean;
  spinning?: boolean;
  symbolTestId?: string;
  cardTestId?: string;
}

/**
 * Circular Analog Vinyl & Brushed Brass Chord Dial centerpiece.
 * Renders outer strobe ticks, grooved obsidian disc, metallic gold tonearm,
 * and brushed brass center label displaying the active chord symbol.
 */
export const ChordDial: React.FC<ChordDialProps> = ({
  chordSymbol,
  eyebrow,
  subtitle,
  active = false,
  spinning = false,
  symbolTestId,
  cardTestId,
}) => {
  return (
    <div
      className={`vinyl-stage ${active ? 'active' : ''} ${spinning ? 'spinning' : ''}`}
      data-testid={cardTestId}
    >
      <div className="vinyl-strobe-ring">
        <div className="vinyl-disc" />
      </div>

      {/* Metallic Gold Pivot Tonearm Accent */}
      <svg className="vinyl-tonearm" viewBox="0 0 80 170" aria-hidden="true">
        <circle cx="58" cy="18" r="12" fill="#2A1E15" stroke="#DFBE73" strokeWidth="2.5" />
        <circle cx="58" cy="18" r="5" fill="#F6E2A5" />
        <path
          d="M58 22 L46 112 L34 134"
          fill="none"
          stroke="url(#brassArmGrad)"
          strokeWidth="5"
          strokeLinecap="round"
          strokeLinejoin="round"
        />
        <rect
          x="25"
          y="130"
          width="14"
          height="20"
          rx="3"
          transform="rotate(24 32 140)"
          fill="#221810"
          stroke="#DFBE73"
          strokeWidth="1.6"
        />
        <circle cx="30" cy="145" r="2.5" fill="#2CD492" />
        <defs>
          <linearGradient id="brassArmGrad" x1="0" y1="0" x2="1" y2="1">
            <stop offset="0%" stopColor="#FAF0CA" />
            <stop offset="50%" stopColor="#DFBE73" />
            <stop offset="100%" stopColor="#96722E" />
          </linearGradient>
        </defs>
      </svg>

      {/* Brushed Brass Center Platter Label */}
      <div className="vinyl-center-label">
        <span className="vinyl-label-eyebrow">{eyebrow}</span>
        <div className="vinyl-chord-big" data-testid={symbolTestId}>
          {chordSymbol}
        </div>
        <span className="vinyl-chord-sub mono">{subtitle}</span>
      </div>
    </div>
  );
};
