import React, { useRef } from 'react';
import type { StudioSegment } from '../types/fretcraft';

interface WaveformTimelineProps {
  peaks: Float32Array;
  durationSec: number;
  currentTimeSec: number;
  segments: StudioSegment[];
  loopA: number | null;
  loopB: number | null;
  onSeek: (sec: number) => void;
}

const CHORD_PALETTE = [
  'rgba(215, 180, 110, 0.24)',
  'rgba(141, 168, 120, 0.22)',
  'rgba(176, 152, 126, 0.22)',
  'rgba(204, 134, 82, 0.22)',
];

export const WaveformTimeline: React.FC<WaveformTimelineProps> = ({
  peaks,
  durationSec,
  currentTimeSec,
  segments,
  loopA,
  loopB,
  onSeek,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);

  const handleClick = (e: React.MouseEvent<HTMLDivElement>) => {
    if (!containerRef.current || durationSec <= 0) return;
    const rect = containerRef.current.getBoundingClientRect();
    const frac = Math.max(0, Math.min(1, (e.clientX - rect.left) / Math.max(1, rect.width)));
    onSeek(frac * durationSec);
  };

  const width = 960;
  const waveHeight = 84;
  const ribbonHeight = 32;
  const totalHeight = waveHeight + ribbonHeight + 8;
  const safeDur = Math.max(0.001, durationSec);
  const playheadX = Math.max(0, Math.min(width, (currentTimeSec / safeDur) * width));

  const hasLoop = loopA !== null && loopB !== null && loopB > loopA;
  const loopX0 = hasLoop ? (loopA! / safeDur) * width : 0;
  const loopX1 = hasLoop ? (loopB! / safeDur) * width : 0;

  return (
    <div
      ref={containerRef}
      className="waveform-box"
      onClick={handleClick}
      role="slider"
      tabIndex={0}
      aria-label="Audio waveform and chord timeline"
      aria-valuemin={0}
      aria-valuemax={Math.round(durationSec)}
      aria-valuenow={Math.round(currentTimeSec)}
      onKeyDown={(e) => {
        if (e.key === 'ArrowRight') {
          e.preventDefault();
          onSeek(Math.min(durationSec, currentTimeSec + 2));
        }
        if (e.key === 'ArrowLeft') {
          e.preventDefault();
          onSeek(Math.max(0, currentTimeSec - 2));
        }
      }}
    >
      <svg viewBox={`0 0 ${width} ${totalHeight}`} width="100%" style={{ display: 'block', height: 'auto' }}>
        {/* A-B Loop Highlight Region */}
        {hasLoop && (
          <rect
            x={loopX0}
            y={0}
            width={Math.max(2, loopX1 - loopX0)}
            height={totalHeight}
            fill="rgba(141, 168, 120, 0.16)"
            stroke="rgba(141, 168, 120, 0.72)"
            strokeWidth={1.5}
            rx={4}
          />
        )}

        {/* Waveform Bars */}
        {Array.from(peaks, (amp, idx) => {
          const barW = width / Math.max(1, peaks.length);
          const x = idx * barW;
          const h = Math.max(3, amp * (waveHeight - 10));
          const y = (waveHeight - h) * 0.5;
          const isPlayed = x <= playheadX;
          return (
            <rect
              key={idx}
              x={x + 0.4}
              y={y}
              width={Math.max(1, barW - 0.8)}
              height={h}
              rx={1}
              fill={isPlayed ? '#DFBE73' : '#4E3B2B'}
            />
          );
        })}

        {/* Synchronized Chord Timeline Ribbon */}
        <g transform={`translate(0, ${waveHeight + 6})`}>
          {segments.map((seg, i) => {
            const x0 = (seg.startSec / safeDur) * width;
            const x1 = (seg.endSec / safeDur) * width;
            const segW = Math.max(2, x1 - x0);
            const isActive = currentTimeSec >= seg.startSec && currentTimeSec < seg.endSec;
            const bg =
              seg.symbol === 'N'
                ? 'rgba(182, 150, 99, 0.14)'
                : isActive
                  ? '#DFBE73'
                  : CHORD_PALETTE[i % CHORD_PALETTE.length];
            return (
              <g key={seg.index}>
                <rect
                  x={x0 + 0.5}
                  y={0}
                  width={Math.max(1, segW - 1)}
                  height={ribbonHeight}
                  rx={5}
                  fill={bg}
                />
                {segW >= 26 && (
                  <text
                    x={x0 + segW * 0.5}
                    y={20}
                    textAnchor="middle"
                    fontSize="11.5"
                    fontWeight="800"
                    fill={isActive ? '#1A120B' : '#F8F1E1'}
                  >
                    {seg.symbol}
                  </text>
                )}
              </g>
            );
          })}
        </g>

        {/* Playhead Cursor */}
        <line
          x1={playheadX}
          y1={0}
          x2={playheadX}
          y2={totalHeight}
          stroke="#CC6B5A"
          strokeWidth={2.2}
        />
        <circle cx={playheadX} cy={5} r={4.5} fill="#CC6B5A" />
      </svg>
    </div>
  );
};
