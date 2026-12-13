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
 * Minimalist Analog Vinyl & Satin Champagne Brass Chord Dial centerpiece.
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

      {/* Subtle Satin Gold Tonearm Accent */}
      <svg className="vinyl-tonearm" viewBox="0 0 80 170" aria-hidden="true">
        <circle cx="58" cy="18" r="11" fill="#221912" stroke="#DDBB74" strokeWidth="2.2" />
        <circle cx="58" cy="18" r="4.5" fill="#F3DFAC" />
        <path
          d="M58 22 L46 112 L34 134"
          fill="none"
          stroke="url(#brassArmGrad)"
          strokeWidth="4.4"
          strokeLinecap="round"
          strokeLinejoin="round"
        />
        <rect
          x="25"
          y="130"
          width="13"
          height="19"
          rx="3"
          transform="rotate(24 32 140)"
          fill="#1E1712"
          stroke="#DDBB74"
          strokeWidth="1.5"
        />
        <circle cx="30" cy="145" r="2.2" fill="#38CFA0" />
        <defs>
          <linearGradient id="brassArmGrad" x1="0" y1="0" x2="1" y2="1">
            <stop offset="0%" stopColor="#F6E5B6" />
            <stop offset="50%" stopColor="#DDBB74" />
            <stop offset="100%" stopColor="#8F6E2E" />
          </linearGradient>
        </defs>
      </svg>

      {/* Satin Champagne Brass Center Medallion */}
      <div className="vinyl-center-label">
        <span className="vinyl-label-eyebrow">{eyebrow}</span>
        <div className="vinyl-chord-big" data-testid={symbolTestId}>
          {chordSymbol}
        </div>
        <span className="vinyl-chord-sub">{subtitle}</span>
      </div>
    </div>
  );
};
