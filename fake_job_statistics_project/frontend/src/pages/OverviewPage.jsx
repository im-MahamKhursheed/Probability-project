import React from 'react';
import { Database, ShieldCheck, ShieldAlert, Percent, ArrowRight, Calculator } from 'lucide-react';
import KpiCard from '../components/KpiCard';
import { BayesianPosteriorChart } from '../charts/StatisticalCharts';
import { LoadingState, ErrorState } from '../components/StatusViews';

export default function OverviewPage({ overview, chartBayes, loading, error, onRetry, onNavigate }) {
  if (loading) return <LoadingState message="Loading statistical overview..." />;
  if (error) return <ErrorState message={error} onRetry={onRetry} />;
  if (!overview) return null;

  const { dataset_info: info, class_distribution: cls } = overview;

  return (
    <div>
      <div
        className="card"
        style={{ background: 'linear-gradient(135deg, #0f172a 0%, #1e293b 100%)', color: '#f8fafc', border: 'none' }}
      >
        <span className="brand-badge">Statistics &amp; Probability Research Study</span>
        <h2 style={{ margin: '0 0 10px', fontSize: '21px', lineHeight: 1.35 }}>
          A Bayesian Approach to Fake Job Posting Detection: A Statistical Analysis of Fraudulent and Legitimate Job Advertisements
        </h2>
        <p style={{ margin: '0 0 16px', color: '#cbd5e1', fontSize: '14.5px', maxWidth: '900px' }}>
          An empirical probability investigation of {info.rows.toLocaleString()} real-world job advertisements across {info.columns} attributes, quantifying how observable posting characteristics shift the probability of employment fraud.
        </p>
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: '10px' }}>
          <button className="btn btn-primary" onClick={() => onNavigate('probability')}>
            <Calculator size={16} />
            Open Probability &amp; Bayes
          </button>
          <button className="btn" onClick={() => onNavigate('descriptive')}>
            View Descriptive Statistics
            <ArrowRight size={15} />
          </button>
        </div>
      </div>

      <div className="kpi-grid">
        <KpiCard
          title="Total Job Postings"
          value={cls.total_postings.toLocaleString()}
          subtitle={`${info.columns} attributes · ${info.exact_duplicate_rows} exact duplicates`}
          icon={Database}
          accent="blue"
        />
        <KpiCard
          title="Legitimate Postings"
          value={cls.legitimate_count.toLocaleString()}
          subtitle={`${cls.legitimate_pct.toFixed(2)}% of total postings`}
          icon={ShieldCheck}
          accent="teal"
        />
        <KpiCard
          title="Fraudulent Postings"
          value={cls.fraudulent_count.toLocaleString()}
          subtitle={`Imbalance ratio: ${cls.imbalance_ratio_legit_to_fraud}:1`}
          icon={ShieldAlert}
          accent="crimson"
        />
        <KpiCard
          title="Baseline Fraud Prior P(F)"
          value={`${cls.fraudulent_pct.toFixed(2)}%`}
          subtitle={`P(F) = ${cls.prior_fraud_prob.toFixed(6)}`}
          icon={Percent}
          accent="amber"
        />
      </div>

      <div className="card">
        <div className="card-header">
          <div>
            <h3 className="card-title">Fraud Risk by Posting Characteristic vs. {cls.fraudulent_pct.toFixed(2)}% Baseline Prior</h3>
            <p className="card-subtitle">
              Posterior probability P(Fraudulent | X) across key structural indicators (red bars exceed the baseline fraud rate; blue bars sit below it)
            </p>
          </div>
        </div>
        <BayesianPosteriorChart
          signals={(chartBayes?.ranked_signals || []).slice(0, 10)}
          priorPct={chartBayes?.prior_fraud_pct || cls.fraudulent_pct}
        />
      </div>

      <div className="two-col-grid">
        <div className="card">
          <h3 className="card-title" style={{ marginBottom: '10px' }}>Dataset Summary</h3>
          <ul style={{ margin: 0, paddingLeft: '18px', color: 'var(--text-secondary)', fontSize: '13.5px', lineHeight: 1.75 }}>
            <li><strong>Sample Size:</strong> {info.rows.toLocaleString()} job postings ({cls.legitimate_count.toLocaleString()} legitimate, {cls.fraudulent_count.toLocaleString()} fraudulent).</li>
            <li><strong>Missing Observations:</strong> {info.total_missing_cells.toLocaleString()} missing cells ({info.overall_missing_pct.toFixed(2)}%), concentrated in salary range (83.96%) and department (64.58%).</li>
            <li><strong>Missingness Handling:</strong> Missing categorical fields are labeled <em>&ldquo;Unknown / Not Specified&rdquo;</em> rather than assumed negative.</li>
          </ul>
        </div>

        <div className="card">
          <h3 className="card-title" style={{ marginBottom: '10px' }}>Key Statistical Findings</h3>
          <ul style={{ margin: 0, paddingLeft: '18px', color: 'var(--text-secondary)', fontSize: '13.5px', lineHeight: 1.75 }}>
            <li><strong>Strongest Indicators:</strong> Omitting a company profile raises fraud probability to <strong>17.74%</strong> (3.66× prior); omitting a company logo raises it to <strong>15.93%</strong> (3.29×).</li>
            <li><strong>Employment &amp; Screening:</strong> Part-time roles (<strong>9.28%</strong>), telecommuting listings (<strong>8.34%</strong>), and missing screening questions (<strong>6.78%</strong>) carry elevated rates.</li>
            <li><strong>Interpretation Scope:</strong> Because legitimate postings outnumber fraudulent ones nearly 20:1, single indicators represent statistical associations rather than deterministic proof.</li>
          </ul>
        </div>
      </div>
    </div>
  );
}
