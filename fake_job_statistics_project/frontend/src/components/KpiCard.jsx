import React from 'react';

export default function KpiCard({ title, value, subtitle, icon: Icon, accent = 'blue' }) {
  const accentMap = {
    blue: { bg: '#eff6ff', fg: '#2563eb' },
    teal: { bg: '#f0fdfa', fg: '#0d9488' },
    crimson: { bg: '#fef2f2', fg: '#dc2626' },
    amber: { bg: '#fffbeb', fg: '#d97706' },
  };
  const colors = accentMap[accent] || accentMap.blue;

  return (
    <div className="kpi-card">
      <div className="kpi-top">
        <span className="kpi-label">{title}</span>
        {Icon && (
          <span className="kpi-icon" style={{ backgroundColor: colors.bg, color: colors.fg }}>
            <Icon size={18} />
          </span>
        )}
      </div>
      <div className="kpi-value">{value}</div>
      {subtitle && <div className="kpi-foot">{subtitle}</div>}
    </div>
  );
}
