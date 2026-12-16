import React from 'react';
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  Cell,
  Legend,
  ReferenceLine,
  PieChart,
  Pie,
  ComposedChart,
  Line,
  AreaChart,
  Area,
} from 'recharts';

export function ClassDistributionChart({ data }) {
  if (!data || data.length === 0) return null;
  const COLORS = ['#0d9488', '#dc2626'];

  return (
    <div style={{ width: '100%', height: 290 }}>
      <ResponsiveContainer>
        <BarChart data={data} margin={{ top: 16, right: 24, left: 10, bottom: 8 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
          <XAxis dataKey="name" tick={{ fill: '#334155', fontSize: 12 }} />
          <YAxis tick={{ fill: '#334155', fontSize: 12 }} />
          <Tooltip
            formatter={(value, _name, item) => [
              `${Number(value).toLocaleString()} postings (${item.payload.percentage}%)`,
              'Count',
            ]}
          />
          <Bar dataKey="count" radius={[6, 6, 0, 0]} maxBarSize={90}>
            {data.map((entry, idx) => (
              <Cell key={entry.name} fill={COLORS[idx % COLORS.length]} />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

export function ClassPieChart({ data }) {
  if (!data || data.length === 0) return null;
  const COLORS = ['#0d9488', '#dc2626'];

  return (
    <div style={{ width: '100%', height: 290 }}>
      <ResponsiveContainer>
        <PieChart>
          <Pie
            data={data}
            dataKey="count"
            nameKey="name"
            cx="50%"
            cy="50%"
            innerRadius={62}
            outerRadius={98}
            paddingAngle={3}
            label={({ name, percentage }) => `${name}: ${percentage}%`}
          >
            {data.map((entry, idx) => (
              <Cell key={entry.name} fill={COLORS[idx % COLORS.length]} />
            ))}
          </Pie>
          <Tooltip formatter={(value) => `${Number(value).toLocaleString()} postings`} />
          <Legend />
        </PieChart>
      </ResponsiveContainer>
    </div>
  );
}

export function MissingValuesChart({ data }) {
  const filtered = (data || []).filter((d) => d.missing_count > 0);
  if (filtered.length === 0) return null;

  return (
    <div style={{ width: '100%', height: 380 }}>
      <ResponsiveContainer>
        <BarChart data={filtered} layout="vertical" margin={{ top: 10, right: 32, left: 45, bottom: 8 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
          <XAxis type="number" domain={[0, 100]} unit="%" tick={{ fill: '#334155', fontSize: 12 }} />
          <YAxis dataKey="column" type="category" width={135} tick={{ fill: '#334155', fontSize: 12 }} />
          <Tooltip
            formatter={(value, _name, item) => [
              `${value}% (${item.payload.missing_count.toLocaleString()} rows)`,
              'Missing Rate',
            ]}
          />
          <Bar dataKey="missing_pct" fill="#2563eb" radius={[0, 5, 5, 0]} maxBarSize={22} />
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

export function NumericHistogramChart({ histogram, compareByClass = true }) {
  if (!histogram || histogram.length === 0) return null;

  return (
    <div style={{ width: '100%', height: 320 }}>
      <ResponsiveContainer>
        <BarChart data={histogram} margin={{ top: 14, right: 20, left: 10, bottom: 38 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
          <XAxis
            dataKey="bin_label"
            tick={{ fill: '#334155', fontSize: 10.5 }}
            interval={0}
            angle={-25}
            textAnchor="end"
            height={58}
          />
          <YAxis unit="%" tick={{ fill: '#334155', fontSize: 12 }} />
          <Tooltip
            formatter={(val, name) => [`${val}%`, name]}
            labelFormatter={(lbl) => `Interval: ${lbl}`}
          />
          <Legend verticalAlign="top" height={30} />
          {compareByClass ? (
            <>
              <Bar dataKey="legit_pct" name="Legitimate (%)" fill="#0d9488" radius={[3, 3, 0, 0]} />
              <Bar dataKey="fraud_pct" name="Fraudulent (%)" fill="#dc2626" radius={[3, 3, 0, 0]} />
            </>
          ) : (
            <Bar dataKey="total_pct" name="All Postings (%)" fill="#2563eb" radius={[3, 3, 0, 0]} />
          )}
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

export function CategoricalFrequencyChart({ categories }) {
  if (!categories || categories.length === 0) return null;
  const topCats = categories.slice(0, 10);

  return (
    <div style={{ width: '100%', height: Math.max(250, topCats.length * 34) }}>
      <ResponsiveContainer>
        <BarChart data={topCats} layout="vertical" margin={{ top: 8, right: 28, left: 30, bottom: 8 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
          <XAxis type="number" unit="%" tick={{ fill: '#334155', fontSize: 12 }} />
          <YAxis dataKey="label" type="category" width={190} tick={{ fill: '#334155', fontSize: 11.5 }} />
          <Tooltip
            formatter={(val, _name, item) => [
              `${val}% (${item.payload.count.toLocaleString()} postings)`,
              'Share',
            ]}
          />
          <Bar dataKey="percentage" fill="#2563eb" radius={[0, 5, 5, 0]} maxBarSize={22} />
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

export function ConditionalComparisonChart({ items, baselinePriorPct }) {
  if (!items || items.length === 0) return null;

  return (
    <div style={{ width: '100%', height: Math.max(320, items.length * 32) }}>
      <ResponsiveContainer>
        <BarChart data={items} layout="vertical" margin={{ top: 14, right: 34, left: 30, bottom: 10 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
          <XAxis type="number" unit="%" tick={{ fill: '#334155', fontSize: 12 }} />
          <YAxis dataKey="display_name" type="category" width={245} tick={{ fill: '#334155', fontSize: 11.5 }} />
          <Tooltip
            formatter={(val, _name, item) => [
              `${val}% (${item.payload.count_fraud.toLocaleString()} / ${item.payload.count_total.toLocaleString()})`,
              'P(Fraudulent | X)',
            ]}
          />
          <ReferenceLine
            x={baselinePriorPct}
            stroke="#0f172a"
            strokeDasharray="4 4"
            label={{ value: `Prior P(F)=${baselinePriorPct}%`, position: 'top', fill: '#0f172a', fontSize: 11 }}
          />
          <Bar dataKey="fraud_rate_pct" radius={[0, 5, 5, 0]} maxBarSize={20}>
            {items.map((entry) => (
              <Cell
                key={entry.display_name}
                fill={entry.fraud_rate_pct > baselinePriorPct ? '#dc2626' : '#0d9488'}
              />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

export function BayesianPosteriorChart({ signals, priorPct }) {
  if (!signals || signals.length === 0) return null;

  return (
    <div style={{ width: '100%', height: Math.max(340, signals.length * 32) }}>
      <ResponsiveContainer>
        <BarChart data={signals} layout="vertical" margin={{ top: 14, right: 36, left: 30, bottom: 10 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
          <XAxis type="number" unit="%" tick={{ fill: '#334155', fontSize: 12 }} />
          <YAxis dataKey="signal" type="category" width={250} tick={{ fill: '#334155', fontSize: 11.5 }} />
          <Tooltip
            formatter={(val, _name, item) => [
              `${val}% (${item.payload.lift}× prior | ${item.payload.count_x_fraud}/${item.payload.count_x})`,
              'Posterior P(F | X)',
            ]}
          />
          <ReferenceLine
            x={priorPct}
            stroke="#0f172a"
            strokeDasharray="4 4"
            label={{ value: `Prior=${priorPct}%`, position: 'top', fill: '#0f172a', fontSize: 11 }}
          />
          <Bar dataKey="posterior_pct" radius={[0, 5, 5, 0]} maxBarSize={20}>
            {signals.map((entry) => (
              <Cell
                key={entry.signal}
                fill={entry.posterior_pct >= 10 ? '#dc2626' : entry.posterior_pct > priorPct ? '#d97706' : '#2563eb'}
              />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

export function NormalityOverlayChart({ curve }) {
  if (!curve || curve.length === 0) return null;

  return (
    <div style={{ width: '100%', height: 310 }}>
      <ResponsiveContainer>
        <ComposedChart data={curve} margin={{ top: 14, right: 20, left: 10, bottom: 36 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
          <XAxis
            dataKey="bin_label"
            tick={{ fill: '#334155', fontSize: 10.5 }}
            interval={0}
            angle={-25}
            textAnchor="end"
            height={54}
          />
          <YAxis tick={{ fill: '#334155', fontSize: 11.5 }} />
          <Tooltip />
          <Legend verticalAlign="top" height={30} />
          <Bar dataKey="empirical_density" name="Observed Density" fill="#93c5fd" radius={[3, 3, 0, 0]} />
          <Line
            type="monotone"
            dataKey="normal_pdf"
            name="Theoretical Normal Curve"
            stroke="#dc2626"
            strokeWidth={2.5}
            dot={false}
          />
        </ComposedChart>
      </ResponsiveContainer>
    </div>
  );
}

export function StandardNormalZChart({ curve, zScore }) {
  if (!curve || curve.length === 0) return null;
  const clampedZ = Math.max(-3.5, Math.min(3.5, Number(zScore || 0)));
  // Find nearest grid point for ReferenceLine categorical axis matching
  let nearest = curve[0].z;
  let bestDist = Infinity;
  for (const pt of curve) {
    const d = Math.abs(pt.z - clampedZ);
    if (d < bestDist) {
      bestDist = d;
      nearest = pt.z;
    }
  }

  return (
    <div style={{ width: '100%', height: 290 }}>
      <ResponsiveContainer>
        <AreaChart data={curve} margin={{ top: 18, right: 24, left: 8, bottom: 10 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
          <XAxis dataKey="z" tick={{ fill: '#334155', fontSize: 11.5 }} />
          <YAxis tick={{ fill: '#334155', fontSize: 11.5 }} />
          <Tooltip formatter={(val) => [val, 'φ(z) Density']} labelFormatter={(z) => `z = ${z}`} />
          <Area type="monotone" dataKey="pdf" stroke="#2563eb" fill="#dbeafe" strokeWidth={2.5} />
          <ReferenceLine
            x={nearest}
            stroke="#dc2626"
            strokeWidth={2}
            strokeDasharray="4 4"
            label={{ value: `z=${Number(zScore).toFixed(2)}`, position: 'top', fill: '#dc2626', fontSize: 11.5 }}
          />
        </AreaChart>
      </ResponsiveContainer>
    </div>
  );
}
