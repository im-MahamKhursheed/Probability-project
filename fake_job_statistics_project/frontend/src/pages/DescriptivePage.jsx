import React, { useEffect, useState } from 'react';
import { ChevronDown, ChevronUp } from 'lucide-react';
import { api } from '../services/api';
import { LoadingState, ErrorState } from '../components/StatusViews';
import { NumericHistogramChart } from '../charts/StatisticalCharts';
import BoxPlotChart from '../charts/BoxPlotChart';

function CollapsibleSection({ title, subtitle, isOpen, onToggle, children }) {
  return (
    <div className="accordion-card">
      <button type="button" className="accordion-trigger" onClick={onToggle} aria-expanded={isOpen}>
        <div>
          <div className="card-title">{title}</div>
          {subtitle && <div className="card-subtitle">{subtitle}</div>}
        </div>
        {isOpen ? <ChevronUp size={18} color="#475569" /> : <ChevronDown size={18} color="#475569" />}
      </button>
      {isOpen && <div className="accordion-body">{children}</div>}
    </div>
  );
}

export default function DescriptivePage() {
  const [desc, setDesc] = useState(null);
  const [selectedNum, setSelectedNum] = useState('description_word_count');
  const [compareHistogram, setCompareHistogram] = useState(true);
  const [selectedCat, setSelectedCat] = useState('employment_type_clean');
  const [openSections, setOpenSections] = useState({
    percentiles: true,
    categorical: false,
    definitions: false,
  });
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  const loadData = async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await api.getDescriptiveStats();
      setDesc(res);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadData();
  }, []);

  const toggleSection = (key) => {
    setOpenSections((prev) => ({ ...prev, [key]: !prev[key] }));
  };

  if (loading) return <LoadingState message="Calculating descriptive statistics..." />;
  if (error) return <ErrorState message={error} onRetry={loadData} />;
  if (!desc) return null;

  const activeMetric =
    desc.numerical_statistics.find((m) => m.column === selectedNum) || desc.numerical_statistics[0];
  const activeCat =
    desc.categorical_distributions.find((c) => c.column === selectedCat) || desc.categorical_distributions[0];

  const ov = activeMetric.overall;
  const lg = activeMetric.legitimate;
  const fr = activeMetric.fraudulent;

  return (
    <div>
      <div className="card" style={{ paddingBottom: '22px' }}>
        <div className="controls-row" style={{ justifyContent: 'space-between', alignItems: 'center', marginBottom: '18px' }}>
          <div>
            <h3 className="card-title">{activeMetric.label}</h3>
            <p className="card-subtitle">{activeMetric.explanation}</p>
          </div>
          <div className="field-group" style={{ maxWidth: '340px', flex: '0 0 auto' }}>
            <label>Select Numerical Variable</label>
            <select
              className="select"
              value={selectedNum}
              onChange={(e) => setSelectedNum(e.target.value)}
            >
              {desc.numerical_statistics.map((m) => (
                <option key={m.column} value={m.column}>
                  {m.label}
                </option>
              ))}
            </select>
          </div>
        </div>

        <div className="kpi-grid" style={{ marginBottom: '22px' }}>
          <div className="kpi-card">
            <div className="kpi-label">Central Tendency</div>
            <div className="kpi-value">{ov.mean.toLocaleString()}</div>
            <div className="kpi-foot">
              Mean · Median (Q2): <strong>{ov.median.toLocaleString()}</strong> · Mode: <strong>{ov.mode?.toLocaleString()}</strong>
            </div>
          </div>
          <div className="kpi-card">
            <div className="kpi-label">Dispersion (Spread)</div>
            <div className="kpi-value">{ov.std_dev.toLocaleString()}</div>
            <div className="kpi-foot">
              Std Dev (s) · Variance (s²): <strong>{ov.variance.toLocaleString()}</strong>
            </div>
          </div>
          <div className="kpi-card">
            <div className="kpi-label">Quartiles &amp; IQR</div>
            <div className="kpi-value">{ov.iqr.toLocaleString()}</div>
            <div className="kpi-foot">
              IQR · Q1: <strong>{ov.q1.toLocaleString()}</strong> · Q3: <strong>{ov.q3.toLocaleString()}</strong>
            </div>
          </div>
          <div className="kpi-card">
            <div className="kpi-label">Min, Max &amp; Range</div>
            <div className="kpi-value">{ov.range.toLocaleString()}</div>
            <div className="kpi-foot">
              Range · Min: <strong>{ov.min.toLocaleString()}</strong> · Max: <strong>{ov.max.toLocaleString()}</strong>
            </div>
          </div>
        </div>

        <div className="two-col-grid" style={{ marginBottom: 0 }}>
          <div style={{ border: '1px solid var(--border)', borderRadius: '10px', padding: '16px' }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '10px', flexWrap: 'wrap', gap: '8px' }}>
              <div>
                <h4 style={{ margin: 0, fontSize: '14px' }}>Distribution Histogram</h4>
                <span style={{ fontSize: '12px', color: 'var(--text-muted)' }}>Percentage of postings per interval</span>
              </div>
              <button className="btn" style={{ padding: '5px 10px', fontSize: '12px' }} onClick={() => setCompareHistogram((v) => !v)}>
                {compareHistogram ? 'Show Combined' : 'Compare Classes'}
              </button>
            </div>
            <NumericHistogramChart histogram={activeMetric.histogram} compareByClass={compareHistogram} />
          </div>

          <div style={{ border: '1px solid var(--border)', borderRadius: '10px', padding: '16px' }}>
            <h4 style={{ margin: '0 0 4px', fontSize: '14px' }}>Box Plot Summary (Q1, Median, Q3 &amp; Whiskers)</h4>
            <p style={{ margin: '0 0 12px', fontSize: '12px', color: 'var(--text-muted)' }}>
              Comparing All, Legitimate, and Fraudulent postings
            </p>
            <BoxPlotChart metric={activeMetric} />
          </div>
        </div>
      </div>

      <CollapsibleSection
        title="Percentiles &amp; Legitimate vs. Fraudulent Comparison"
        subtitle={`Detailed quantile breakdown (P5–P99) and subgroup spread across n = ${ov.count.toLocaleString()} observations`}
        isOpen={openSections.percentiles}
        onToggle={() => toggleSection('percentiles')}
      >
        <h4 style={{ margin: '14px 0 8px', fontSize: '13.5px' }}>Percentiles</h4>
        <div className="table-wrap" style={{ marginBottom: '18px' }}>
          <table className="data-table">
            <thead>
              <tr>
                <th>P5</th>
                <th>P10</th>
                <th>P25 (Q1)</th>
                <th>P50 (Median)</th>
                <th>P75 (Q3)</th>
                <th>P90</th>
                <th>P95</th>
                <th>P99</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td className="mono">{ov.percentiles.p5.toLocaleString()}</td>
                <td className="mono">{ov.percentiles.p10.toLocaleString()}</td>
                <td className="mono">{ov.percentiles.p25.toLocaleString()}</td>
                <td className="mono"><strong>{ov.percentiles.p50.toLocaleString()}</strong></td>
                <td className="mono">{ov.percentiles.p75.toLocaleString()}</td>
                <td className="mono">{ov.percentiles.p90.toLocaleString()}</td>
                <td className="mono">{ov.percentiles.p95.toLocaleString()}</td>
                <td className="mono">{ov.percentiles.p99.toLocaleString()}</td>
              </tr>
            </tbody>
          </table>
        </div>

        <h4 style={{ margin: '0 0 8px', fontSize: '13.5px' }}>Group Comparison</h4>
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>Group</th>
                <th>n</th>
                <th>Mean</th>
                <th>Median (Q2)</th>
                <th>Q1 – Q3 (IQR)</th>
                <th>Std Dev (s)</th>
                <th>Variance (s²)</th>
                <th>Min – Max</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td><strong>All Postings</strong></td>
                <td className="mono">{ov.count.toLocaleString()}</td>
                <td className="mono">{ov.mean.toLocaleString()}</td>
                <td className="mono">{ov.median.toLocaleString()}</td>
                <td className="mono">{ov.q1.toLocaleString()} – {ov.q3.toLocaleString()} ({ov.iqr.toLocaleString()})</td>
                <td className="mono">{ov.std_dev.toLocaleString()}</td>
                <td className="mono">{ov.variance.toLocaleString()}</td>
                <td className="mono">{ov.min.toLocaleString()} – {ov.max.toLocaleString()}</td>
              </tr>
              <tr>
                <td><span className="badge badge-teal">Legitimate (0)</span></td>
                <td className="mono">{lg.count.toLocaleString()}</td>
                <td className="mono">{lg.mean.toLocaleString()}</td>
                <td className="mono">{lg.median.toLocaleString()}</td>
                <td className="mono">{lg.q1.toLocaleString()} – {lg.q3.toLocaleString()} ({lg.iqr.toLocaleString()})</td>
                <td className="mono">{lg.std_dev.toLocaleString()}</td>
                <td className="mono">{lg.variance.toLocaleString()}</td>
                <td className="mono">{lg.min.toLocaleString()} – {lg.max.toLocaleString()}</td>
              </tr>
              <tr>
                <td><span className="badge badge-crimson">Fraudulent (1)</span></td>
                <td className="mono">{fr.count.toLocaleString()}</td>
                <td className="mono">{fr.mean.toLocaleString()}</td>
                <td className="mono">{fr.median.toLocaleString()}</td>
                <td className="mono">{fr.q1.toLocaleString()} – {fr.q3.toLocaleString()} ({fr.iqr.toLocaleString()})</td>
                <td className="mono">{fr.std_dev.toLocaleString()}</td>
                <td className="mono">{fr.variance.toLocaleString()}</td>
                <td className="mono">{fr.min.toLocaleString()} – {fr.max.toLocaleString()}</td>
              </tr>
            </tbody>
          </table>
        </div>
        <p style={{ margin: '10px 0 0', fontSize: '12.5px', color: 'var(--text-muted)' }}>
          Mann–Whitney U comparison between Legitimate and Fraudulent distributions: U = {activeMetric.mann_whitney_u.toLocaleString()}, p = {activeMetric.mann_whitney_p.toExponential(2)}.
        </p>
      </CollapsibleSection>

      <CollapsibleSection
        title="Categorical Frequency Distributions"
        subtitle="Observed category counts and percentages (missing entries isolated as Unknown / Not Specified)"
        isOpen={openSections.categorical}
        onToggle={() => toggleSection('categorical')}
      >
        <div className="controls-row" style={{ marginTop: '14px', justifyContent: 'flex-end' }}>
          <div className="field-group" style={{ maxWidth: '280px', flex: '0 0 auto' }}>
            <label>Select Categorical Variable</label>
            <select className="select" value={selectedCat} onChange={(e) => setSelectedCat(e.target.value)}>
              {desc.categorical_distributions.map((c) => (
                <option key={c.column} value={c.column}>
                  {c.label}
                </option>
              ))}
            </select>
          </div>
        </div>
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>Category</th>
                <th>Frequency</th>
                <th>Percentage</th>
              </tr>
            </thead>
            <tbody>
              {activeCat.categories.map((row) => (
                <tr key={row.label}>
                  <td><strong>{row.label}</strong></td>
                  <td className="mono">{row.count.toLocaleString()}</td>
                  <td className="mono">{row.percentage.toFixed(2)}%</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </CollapsibleSection>

      <CollapsibleSection
        title="Statistical Measure Definitions &amp; Variable Selection Note"
        subtitle="Why derived numerical features are analyzed and how each summary measure is interpreted"
        isOpen={openSections.definitions}
        onToggle={() => toggleSection('definitions')}
      >
        <div className="callout callout-info" style={{ margin: '14px 0' }}>
          Binary indicators (0/1) and posting identifiers do not represent continuous measurement scales, so they are summarized via counts and proportions rather than means or standard deviations.
        </div>
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(280px, 1fr))', gap: '10px' }}>
          {desc.measure_explanations.map((m) => (
            <div key={m.measure} style={{ border: '1px solid var(--border)', borderRadius: '8px', padding: '12px 14px' }}>
              <strong style={{ fontSize: '13.5px', display: 'block' }}>{m.measure}</strong>
              <code style={{ fontSize: '12px', color: 'var(--accent-blue)' }}>{m.formula}</code>
              <p style={{ margin: '6px 0 0', fontSize: '13px', color: 'var(--text-secondary)' }}>{m.purpose}</p>
            </div>
          ))}
        </div>
      </CollapsibleSection>
    </div>
  );
}
