import React from 'react';

/**
 * Clean, data-driven SVG Horizontal Box Plot comparing Overall, Legitimate, and Fraudulent
 * distributions using exact Q1, Q2 (Median), Q3, Tukey Whiskers, and Mean markers.
 */
export default function BoxPlotChart({ metric }) {
  if (!metric || !metric.overall) return null;

  const groups = [
    { label: 'All Postings', stats: metric.overall, color: '#2563eb', fill: '#dbeafe' },
    { label: 'Legitimate (0)', stats: metric.legitimate, color: '#0d9488', fill: '#ccfbf1' },
    { label: 'Fraudulent (1)', stats: metric.fraudulent, color: '#dc2626', fill: '#fee2e2' },
  ];

  // Scale horizontally across Tukey whisker range [min_whisker, max_whisker] or P99 so box is readable
  const minVal = Math.min(...groups.map((g) => g.stats.whisker_low));
  const maxVal = Math.max(...groups.map((g) => g.stats.whisker_high));
  const span = Math.max(1e-6, maxVal - minVal);
  const padLeft = 135;
  const padRight = 30;
  const plotWidth = 540;
  const totalWidth = padLeft + plotWidth + padRight;
  const rowHeight = 58;
  const topPad = 24;
  const totalHeight = topPad + groups.length * rowHeight + 42;

  const toX = (val) => padLeft + ((val - minVal) / span) * plotWidth;
  const ticks = [0, 0.25, 0.5, 0.75, 1].map((t) => minVal + t * span);

  return (
    <div style={{ width: '100%', overflowX: 'auto' }}>
      <svg
        viewBox={`0 0 ${totalWidth} ${totalHeight}`}
        style={{ width: '100%', maxWidth: '760px', height: 'auto', display: 'block' }}
        role="img"
        aria-label={`Box plot comparison for ${metric.label}`}
      >
        {/* Grid lines */}
        {ticks.map((tk, idx) => {
          const x = toX(tk);
          return (
            <g key={idx}>
              <line
                x1={x}
                y1={topPad - 6}
                x2={x}
                y2={topPad + groups.length * rowHeight}
                stroke="#e2e8f0"
                strokeDasharray="3 3"
              />
              <text
                x={x}
                y={topPad + groups.length * rowHeight + 18}
                textAnchor="middle"
                fontSize="11"
                fill="#475569"
              >
                {tk >= 100 ? Math.round(tk).toLocaleString() : tk.toFixed(1)}
              </text>
            </g>
          );
        })}

        {groups.map((g, idx) => {
          const cy = topPad + idx * rowHeight + rowHeight / 2;
          const xLow = toX(g.stats.whisker_low);
          const xQ1 = toX(g.stats.q1);
          const xMed = toX(g.stats.median);
          const xQ3 = toX(g.stats.q3);
          const xHigh = toX(g.stats.whisker_high);
          const xMean = toX(Math.min(maxVal, Math.max(minVal, g.stats.mean)));
          const boxW = Math.max(2, xQ3 - xQ1);

          return (
            <g key={g.label}>
              <text x={10} y={cy + 4} fontSize="12" fontWeight="600" fill="#0f172a">
                {g.label}
              </text>

              {/* Whisker horizontal line */}
              <line x1={xLow} y1={cy} x2={xHigh} y2={cy} stroke={g.color} strokeWidth="2" />
              {/* Whisker caps */}
              <line x1={xLow} y1={cy - 9} x2={xLow} y2={cy + 9} stroke={g.color} strokeWidth="2" />
              <line x1={xHigh} y1={cy - 9} x2={xHigh} y2={cy + 9} stroke={g.color} strokeWidth="2" />

              {/* IQR Box */}
              <rect
                x={xQ1}
                y={cy - 14}
                width={boxW}
                height={28}
                rx={4}
                fill={g.fill}
                stroke={g.color}
                strokeWidth="2"
              />

              {/* Median line */}
              <line x1={xMed} y1={cy - 14} x2={xMed} y2={cy + 14} stroke="#0f172a" strokeWidth="2.5" />

              {/* Mean diamond */}
              <polygon
                points={`${xMean},${cy - 5} ${xMean + 5},${cy} ${xMean},${cy + 5} ${xMean - 5},${cy}`}
                fill="#d97706"
                stroke="#0f172a"
                strokeWidth="0.8"
              />
            </g>
          );
        })}

        {/* Axis label */}
        <text
          x={padLeft + plotWidth / 2}
          y={totalHeight - 4}
          textAnchor="middle"
          fontSize="11"
          fill="#64748b"
        >
          {metric.label} ({metric.unit}) — Whiskers show 1.5×IQR range; vertical dark line = Median (Q2); amber diamond = Mean
        </text>
      </svg>
    </div>
  );
}
