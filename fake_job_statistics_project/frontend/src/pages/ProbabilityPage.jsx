import React, { useEffect, useState, useCallback } from 'react';
import { CheckCircle2, AlertCircle } from 'lucide-react';
import { api } from '../services/api';
import { LoadingState, ErrorState } from '../components/StatusViews';
import ContingencyTable from '../components/ContingencyTable';
import {
  NormalityOverlayChart,
  StandardNormalZChart,
} from '../charts/StatisticalCharts';

const NUMERICAL_OPTIONS = [
  { key: 'missing_fields_count', label: 'Missing Fields per Posting (columns)' },
  { key: 'title_char_length', label: 'Job Title Length (characters)' },
  { key: 'description_word_count', label: 'Job Description Word Count (words)' },
  { key: 'description_char_length', label: 'Job Description Length (characters)' },
  { key: 'company_profile_char_length', label: 'Company Profile Length (characters)' },
  { key: 'requirements_char_length', label: 'Requirements Length (characters)' },
];

export default function ProbabilityPage() {
  const [tab, setTab] = useState('bayes');

  // Unified Bayes & Conditional Probability state
  const [features, setFeatures] = useState([]);
  const [bayesSummary, setBayesSummary] = useState(null);
  const [selectedFeature, setSelectedFeature] = useState('has_company_logo');
  const [selectedValue, setSelectedValue] = useState('0');
  const [calcResult, setCalcResult] = useState(null);
  const [bayesDetailView, setBayesDetailView] = useState('contingency');

  // Probability laws state
  const [eventAKey, setEventAKey] = useState('has_company_logo');
  const [eventAVal, setEventAVal] = useState('0');
  const [eventBKey, setEventBKey] = useState('has_questions');
  const [eventBVal, setEventBVal] = useState('0');
  const [lawsData, setLawsData] = useState(null);

  // Normal distribution & Z-score state
  const [normVar, setNormVar] = useState('missing_fields_count');
  const [xInput, setXInput] = useState('6');
  const [normData, setNormData] = useState(null);
  const [distChartMode, setDistChartMode] = useState('overlay');

  const [loading, setLoading] = useState(true);
  const [calculatingBayes, setCalculatingBayes] = useState(false);
  const [error, setError] = useState(null);

  const loadInitial = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [featRes, sumRes, lawsRes, normRes] = await Promise.all([
        api.getBayesianFeatures(),
        api.getBayesianSummary(),
        api.getProbabilityLaws({
          eventAKey: 'has_company_logo',
          eventAValue: '0',
          eventBKey: 'has_questions',
          eventBValue: '0',
        }),
        api.getDistributionNormality('missing_fields_count', 6),
      ]);

      const featList = featRes.features || [];
      setFeatures(featList);
      setBayesSummary(sumRes);
      setLawsData(lawsRes);
      setNormData(normRes);

      if (featList.length > 0) {
        const defaultFeat = featList[0];
        const defaultOpt = defaultFeat.options[0];
        setSelectedFeature(defaultFeat.feature_key);
        setSelectedValue(defaultOpt.value);
        const calc = await api.calculateBayes(defaultFeat.feature_key, defaultOpt.value);
        setCalcResult(calc);
      }
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadInitial();
  }, [loadInitial]);

  const runBayesCalculation = async (fKey, obsVal) => {
    setCalculatingBayes(true);
    setError(null);
    try {
      const res = await api.calculateBayes(fKey, obsVal);
      setCalcResult(res);
    } catch (err) {
      setError(err.message);
    } finally {
      setCalculatingBayes(false);
    }
  };

  const updateLaws = async (aKey, aVal, bKey, bVal) => {
    setError(null);
    try {
      const res = await api.getProbabilityLaws({
        eventAKey: aKey,
        eventAValue: aVal,
        eventBKey: bKey,
        eventBValue: bVal,
      });
      setLawsData(res);
    } catch (err) {
      setError(err.message);
    }
  };

  const updateNormality = async (col, xVal) => {
    setError(null);
    try {
      const res = await api.getDistributionNormality(col, xVal);
      setNormData(res);
    } catch (err) {
      setError(err.message);
    }
  };

  if (loading) return <LoadingState message="Calculating probability models..." />;
  if (error && !calcResult) return <ErrorState message={error} onRetry={loadInitial} />;

  const activeFeatureObj = features.find((f) => f.feature_key === selectedFeature);
  const featAObj = features.find((f) => f.feature_key === eventAKey);
  const featBObj = features.find((f) => f.feature_key === eventBKey);

  return (
    <div>
      <div className="tabs">
        <button className={`tab-btn ${tab === 'bayes' ? 'active' : ''}`} onClick={() => setTab('bayes')}>
          Conditional Probability &amp; Bayes&apos; Theorem
        </button>
        <button className={`tab-btn ${tab === 'laws' ? 'active' : ''}`} onClick={() => setTab('laws')}>
          Probability Laws
        </button>
        <button className={`tab-btn ${tab === 'normal' ? 'active' : ''}`} onClick={() => setTab('normal')}>
          Distributions &amp; Z-Scores
        </button>
      </div>

      {error && <ErrorState message={error} />}

      {tab === 'bayes' && (
        <div>
          <div className="card">
            <div className="card-header">
              <div>
                <h3 className="card-title">Unified Conditional &amp; Bayesian Probability Calculator</h3>
                <p className="card-subtitle">
                  Compute conditional probability P(F | X) via Bayes&apos; Theorem and verify it directly against observed contingency counts
                </p>
              </div>
              <span className="badge badge-teal">
                <CheckCircle2 size={14} /> Direct Verification Active
              </span>
            </div>

            <div className="controls-row">
              <div className="field-group">
                <label>Job Characteristic</label>
                <select
                  className="select"
                  value={selectedFeature}
                  onChange={(e) => {
                    const newKey = e.target.value;
                    setSelectedFeature(newKey);
                    const feat = features.find((f) => f.feature_key === newKey);
                    const firstVal = feat?.options?.[0]?.value || '0';
                    setSelectedValue(firstVal);
                    runBayesCalculation(newKey, firstVal);
                  }}
                >
                  {features.map((f) => (
                    <option key={f.feature_key} value={f.feature_key}>
                      {f.label}
                    </option>
                  ))}
                </select>
              </div>

              <div className="field-group">
                <label>Observed Value (X)</label>
                <select
                  className="select"
                  value={selectedValue}
                  onChange={(e) => {
                    const val = e.target.value;
                    setSelectedValue(val);
                    runBayesCalculation(selectedFeature, val);
                  }}
                >
                  {(activeFeatureObj?.options || []).map((opt) => (
                    <option key={opt.value} value={opt.value}>
                      {opt.label} ({opt.count.toLocaleString()})
                    </option>
                  ))}
                </select>
              </div>
            </div>

            {calcResult && calcResult.undefined && (
              <div className="callout callout-error">
                <AlertCircle size={16} /> <strong>Undefined Posterior:</strong> {calcResult.error_reason}
              </div>
            )}

            {calcResult && !calcResult.undefined && (
              <>
                <div className="kpi-grid" style={{ marginTop: '8px', opacity: calculatingBayes ? 0.65 : 1 }}>
                  <div className="kpi-card">
                    <div className="kpi-label">Prior P(F)</div>
                    <div className="kpi-value">{calcResult.probabilities.prior_p_f_pct.toFixed(2)}%</div>
                    <div className="kpi-foot mono">
                      {calcResult.counts.total_fraudulent.toLocaleString()} / {calcResult.counts.total_postings.toLocaleString()} = {calcResult.probabilities.prior_p_f.toFixed(6)}
                    </div>
                  </div>
                  <div className="kpi-card">
                    <div className="kpi-label">Likelihood P(X | F)</div>
                    <div className="kpi-value" style={{ color: 'var(--accent-blue)' }}>
                      {calcResult.probabilities.likelihood_p_x_given_f_pct.toFixed(2)}%
                    </div>
                    <div className="kpi-foot mono">
                      {calcResult.counts.fraud_and_x_count.toLocaleString()} / {calcResult.counts.total_fraudulent.toLocaleString()} = {calcResult.probabilities.likelihood_p_x_given_f.toFixed(6)}
                    </div>
                  </div>
                  <div className="kpi-card">
                    <div className="kpi-label">Evidence P(X)</div>
                    <div className="kpi-value" style={{ color: 'var(--accent-amber)' }}>
                      {calcResult.probabilities.evidence_p_x_pct.toFixed(2)}%
                    </div>
                    <div className="kpi-foot mono">
                      {calcResult.counts.observed_x_count.toLocaleString()} / {calcResult.counts.total_postings.toLocaleString()} = {calcResult.probabilities.evidence_p_x.toFixed(6)}
                    </div>
                  </div>
                  <div
                    className="kpi-card"
                    style={{
                      borderColor:
                        calcResult.probabilities.posterior_p_f_given_x > calcResult.probabilities.prior_p_f
                          ? '#fca5a5'
                          : '#99f6e4',
                    }}
                  >
                    <div className="kpi-label">Posterior P(F | X)</div>
                    <div
                      className="kpi-value"
                      style={{
                        color:
                          calcResult.probabilities.posterior_p_f_given_x > calcResult.probabilities.prior_p_f
                            ? 'var(--accent-crimson)'
                            : 'var(--accent-teal)',
                      }}
                    >
                      {calcResult.probabilities.posterior_p_f_given_x_pct.toFixed(2)}%
                    </div>
                    <div className="kpi-foot">
                      Lift: <strong>{calcResult.probabilities.posterior_to_prior_lift?.toFixed(2)}×</strong> · Direct:{' '}
                      <span className="mono">{calcResult.counts.fraud_and_x_count}/{calcResult.counts.observed_x_count}</span>
                    </div>
                  </div>
                </div>

                <div className="formula-box" style={{ marginBottom: '14px', fontSize: '13.5px' }}>
                  P(F | X) = [ P(X | F) × P(F) ] / P(X) = ({calcResult.probabilities.likelihood_p_x_given_f.toFixed(6)} × {calcResult.probabilities.prior_p_f.toFixed(6)}) / {calcResult.probabilities.evidence_p_x.toFixed(6)} = {calcResult.probabilities.posterior_p_f_given_x.toFixed(6)} ({calcResult.probabilities.posterior_p_f_given_x_pct.toFixed(2)}%)
                  <span style={{ display: 'block', fontSize: '12px', color: '#94a3b8', marginTop: '6px' }}>
                    Direct Conditional Verification: Count(F ∩ X) / Count(X) = {calcResult.counts.fraud_and_x_count.toLocaleString()} / {calcResult.counts.observed_x_count.toLocaleString()} = {calcResult.probabilities.direct_conditional_p_f_given_x.toFixed(6)} (diff = {calcResult.probabilities.abs_verification_diff.toExponential(1)})
                  </span>
                </div>

                <div className="callout callout-success" style={{ marginBottom: '14px' }}>
                  <strong>Interpretation:</strong> {calcResult.interpretation}
                </div>

                <div className="callout callout-warn">
                  <strong>Statistical Estimate Notice:</strong> Posteriors reflect historical dataset frequencies (N = 17,880). They indicate statistical association rather than causal proof or guaranteed individual predictions.
                </div>
              </>
            )}
          </div>

          <div className="card">
            <div className="card-header" style={{ alignItems: 'center' }}>
              <div>
                <h3 className="card-title">
                  {bayesDetailView === 'contingency'
                    ? `Contingency Table: ${calcResult?.feature_label || ''}`
                    : 'Prior vs. Posterior Comparison Across Characteristics'}
                </h3>
                <p className="card-subtitle">
                  {bayesDetailView === 'contingency'
                    ? calcResult?.missing_policy
                    : `Comparing updated posteriors P(F | X) against the ${bayesSummary?.prior_fraud_pct?.toFixed(2)}% baseline prior`}
                </p>
              </div>
              <div className="tabs" style={{ marginBottom: 0 }}>
                <button
                  className={`tab-btn ${bayesDetailView === 'contingency' ? 'active' : ''}`}
                  onClick={() => setBayesDetailView('contingency')}
                >
                  Contingency Table
                </button>
                <button
                  className={`tab-btn ${bayesDetailView === 'comparison' ? 'active' : ''}`}
                  onClick={() => setBayesDetailView('comparison')}
                >
                  Prior vs. Posterior Table
                </button>
              </div>
            </div>

            {bayesDetailView === 'contingency' && calcResult && (
              <ContingencyTable table={calcResult.contingency_table} />
            )}

            {bayesDetailView === 'comparison' && bayesSummary && (
              <div className="table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Characteristic &amp; Observed State (X)</th>
                      <th>Count n(X)</th>
                      <th>Prior P(F)</th>
                      <th>Likelihood P(X|F)</th>
                      <th>Evidence P(X)</th>
                      <th>Posterior P(F|X)</th>
                      <th>Lift vs. Prior</th>
                    </tr>
                  </thead>
                  <tbody>
                    {bayesSummary.ranked_risk_signals.map((sig) => (
                      <tr key={`${sig.feature_key}-${sig.observed_value}`}>
                        <td>
                          <strong>{sig.feature_label}</strong>: {sig.observed_label}
                        </td>
                        <td className="mono">{sig.counts.observed_x_count.toLocaleString()}</td>
                        <td className="mono">{sig.probabilities.prior_p_f_pct.toFixed(2)}%</td>
                        <td className="mono">{sig.probabilities.likelihood_p_x_given_f_pct.toFixed(2)}%</td>
                        <td className="mono">{sig.probabilities.evidence_p_x_pct.toFixed(2)}%</td>
                        <td>
                          <span
                            className={`badge ${
                              sig.probabilities.posterior_p_f_given_x_pct > sig.probabilities.prior_p_f_pct
                                ? 'badge-crimson'
                                : 'badge-teal'
                            }`}
                          >
                            {sig.probabilities.posterior_p_f_given_x_pct.toFixed(2)}%
                          </span>
                        </td>
                        <td className="mono">{sig.probabilities.posterior_to_prior_lift?.toFixed(2)}×</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </div>
      )}

      {tab === 'laws' && lawsData && (
        <div className="card">
          <div className="card-header">
            <div>
              <h3 className="card-title">Probability Laws Calculator</h3>
              <p className="card-subtitle">
                Choose two posting events A and B to compute Complement, Addition, Multiplication, and Independence laws
              </p>
            </div>
          </div>

          <div className="controls-row">
            <div className="field-group">
              <label>Event A Characteristic</label>
              <select
                className="select"
                value={eventAKey}
                onChange={(e) => {
                  const newK = e.target.value;
                  const firstV = features.find((f) => f.feature_key === newK)?.options?.[0]?.value || '0';
                  setEventAKey(newK);
                  setEventAVal(firstV);
                  updateLaws(newK, firstV, eventBKey, eventBVal);
                }}
              >
                {features.map((f) => (
                  <option key={f.feature_key} value={f.feature_key}>{f.label}</option>
                ))}
              </select>
            </div>
            <div className="field-group">
              <label>Event A Observed State</label>
              <select
                className="select"
                value={eventAVal}
                onChange={(e) => {
                  const newV = e.target.value;
                  setEventAVal(newV);
                  updateLaws(eventAKey, newV, eventBKey, eventBVal);
                }}
              >
                {(featAObj?.options || []).map((o) => (
                  <option key={o.value} value={o.value}>{o.label}</option>
                ))}
              </select>
            </div>
            <div className="field-group">
              <label>Event B Characteristic</label>
              <select
                className="select"
                value={eventBKey}
                onChange={(e) => {
                  const newK = e.target.value;
                  const firstV = features.find((f) => f.feature_key === newK)?.options?.[0]?.value || '0';
                  setEventBKey(newK);
                  setEventBVal(firstV);
                  updateLaws(eventAKey, eventAVal, newK, firstV);
                }}
              >
                {features.map((f) => (
                  <option key={f.feature_key} value={f.feature_key}>{f.label}</option>
                ))}
              </select>
            </div>
            <div className="field-group">
              <label>Event B Observed State</label>
              <select
                className="select"
                value={eventBVal}
                onChange={(e) => {
                  const newV = e.target.value;
                  setEventBVal(newV);
                  updateLaws(eventAKey, eventAVal, eventBKey, newV);
                }}
              >
                {(featBObj?.options || []).map((o) => (
                  <option key={o.value} value={o.value}>{o.label}</option>
                ))}
              </select>
            </div>
          </div>

          <div className="two-col-grid">
            <div className="step-card">
              <div className="step-num">Complement Law</div>
              <div className="step-title">P(Aᶜ) = 1 − P(A)</div>
              <p style={{ margin: '4px 0', fontSize: '13px', color: 'var(--text-secondary)' }}>
                <strong>A:</strong> {lawsData.event_a.label} · <strong>B:</strong> {lawsData.event_b.label}
              </p>
              <div className="mono" style={{ fontSize: '13px', marginTop: '6px' }}>
                P(A) = <strong>{lawsData.event_a.p_a_pct}%</strong> · P(Aᶜ) = <strong>{lawsData.event_a.p_not_a_pct}%</strong>
              </div>
              <div className="mono" style={{ fontSize: '13px', marginTop: '4px' }}>
                P(B) = <strong>{lawsData.event_b.p_b_pct}%</strong> · P(Bᶜ) = <strong>{lawsData.event_b.p_not_b_pct}%</strong>
              </div>
            </div>

            <div className="step-card">
              <div className="step-num">Addition Law (Union)</div>
              <div className="step-title">{lawsData.addition_law.formula}</div>
              <div className="step-val">{lawsData.addition_law.p_a_or_b_pct}%</div>
              <div className="mono" style={{ fontSize: '12.5px', color: 'var(--text-secondary)' }}>
                = {lawsData.event_a.p_a.toFixed(4)} + {lawsData.event_b.p_b.toFixed(4)} − {lawsData.multiplication_law.p_a_and_b_direct.toFixed(4)}
              </div>
              <p style={{ margin: '6px 0 0', fontSize: '13px', color: 'var(--text-secondary)' }}>
                {lawsData.addition_law.union_count.toLocaleString()} postings satisfy A or B (overlap n(A ∩ B) = {lawsData.addition_law.intersection_count.toLocaleString()}).
              </p>
            </div>
          </div>

          <div className="two-col-grid" style={{ marginBottom: 0 }}>
            <div className="step-card">
              <div className="step-num">Multiplication Law (Intersection)</div>
              <div className="step-title">{lawsData.multiplication_law.formula}</div>
              <div className="step-val">{lawsData.multiplication_law.p_a_and_b_pct}%</div>
              <div className="mono" style={{ fontSize: '12.5px', color: 'var(--text-secondary)' }}>
                P(A) × P(B | A) = {lawsData.event_a.p_a.toFixed(4)} × {(lawsData.multiplication_law.p_b_given_a ?? 0).toFixed(4)}
              </div>
              <p style={{ margin: '6px 0 0', fontSize: '13px', color: 'var(--text-secondary)' }}>
                Expected under independence: {lawsData.multiplication_law.p_independent_expected_pct}% vs. observed {lawsData.multiplication_law.p_a_and_b_pct}% ({lawsData.multiplication_law.approximately_independent ? 'approximately independent' : 'dependent'}).
              </p>
            </div>

            <div className="step-card">
              <div className="step-num">Joint Fraud Probability</div>
              <div className="step-title">P(F | A ∩ B)</div>
              <div className="step-val" style={{ color: 'var(--accent-crimson)' }}>
                {lawsData.joint_fraud_risk.p_fraud_given_ab_pct !== null
                  ? `${lawsData.joint_fraud_risk.p_fraud_given_ab_pct}%`
                  : 'Undefined (n = 0)'}
              </div>
              <p style={{ margin: '6px 0 0', fontSize: '13px', color: 'var(--text-secondary)' }}>
                {lawsData.joint_fraud_risk.n_a_and_b > 0
                  ? `${lawsData.joint_fraud_risk.n_fraud_and_ab.toLocaleString()} fraudulent out of ${lawsData.joint_fraud_risk.n_a_and_b.toLocaleString()} postings with both A and B (${lawsData.joint_fraud_risk.lift_vs_prior}× prior).`
                  : 'No postings satisfy both A and B simultaneously.'}
              </p>
            </div>
          </div>
        </div>
      )}

      {tab === 'normal' && normData && (
        <div>
          <div className="callout callout-warn" style={{ marginBottom: '18px' }}>
            <strong>Normality Diagnostic ({normData.label}):</strong> {normData.normality_assessment}
          </div>

          <div className="card">
            <div className="controls-row">
              <div className="field-group">
                <label>Select Numerical Variable</label>
                <select
                  className="select"
                  value={normVar}
                  onChange={(e) => {
                    const col = e.target.value;
                    setNormVar(col);
                    const defaultX = col === 'missing_fields_count' ? '6' : '';
                    setXInput(defaultX);
                    updateNormality(col, defaultX === '' ? null : Number(defaultX));
                  }}
                >
                  {NUMERICAL_OPTIONS.map((opt) => (
                    <option key={opt.key} value={opt.key}>{opt.label}</option>
                  ))}
                </select>
              </div>
              <div className="field-group" style={{ maxWidth: '220px' }}>
                <label>Test Value (x)</label>
                <input
                  className="input"
                  type="number"
                  step="any"
                  value={xInput}
                  onChange={(e) => setXInput(e.target.value)}
                  placeholder="Enter value x..."
                />
              </div>
              <button
                className="btn btn-primary"
                onClick={() => updateNormality(normVar, xInput === '' ? null : Number(xInput))}
              >
                Compute Z-Score
              </button>
            </div>

            <div className="kpi-grid">
              <div className="kpi-card">
                <div className="kpi-label">Mean (μ) &amp; Std Dev (σ)</div>
                <div className="kpi-value">{normData.mean.toLocaleString()}</div>
                <div className="kpi-foot">σ = {normData.std_dev.toLocaleString()} · Skewness = {normData.skewness}</div>
              </div>
              <div className="kpi-card">
                <div className="kpi-label">Z-Score</div>
                <div className="kpi-value" style={{ color: 'var(--accent-blue)' }}>
                  {normData.z_score_calc.z_score >= 0 ? `+${normData.z_score_calc.z_score}` : normData.z_score_calc.z_score}
                </div>
                <div className="kpi-foot mono">
                  ({normData.z_score_calc.x_value} − {normData.mean}) / {normData.std_dev}
                </div>
              </div>
              <div className="kpi-card">
                <div className="kpi-label">Theoretical Normal Φ(z)</div>
                <div className="kpi-value">{normData.z_score_calc.theoretical_normal_percentile}%</div>
                <div className="kpi-foot">Upper tail P(Z &gt; z) = {normData.z_score_calc.theoretical_upper_tail_pct}%</div>
              </div>
              <div className="kpi-card">
                <div className="kpi-label">Actual Empirical Percentile</div>
                <div className="kpi-value" style={{ color: 'var(--accent-teal)' }}>
                  {normData.z_score_calc.actual_empirical_percentile}%
                </div>
                <div className="kpi-foot">
                  Gap vs. Normal: {normData.z_score_calc.percentile_gap > 0 ? `+${normData.z_score_calc.percentile_gap}%` : `${normData.z_score_calc.percentile_gap}%`}
                </div>
              </div>
            </div>

            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '10px', flexWrap: 'wrap', gap: '8px' }}>
              <h4 style={{ margin: 0, fontSize: '14px' }}>
                {distChartMode === 'overlay'
                  ? 'Observed Density vs. Theoretical Normal Curve'
                  : `Standard Normal Distribution N(0, 1) — z = ${normData.z_score_calc.z_score}`}
              </h4>
              <div className="tabs" style={{ marginBottom: 0 }}>
                <button
                  className={`tab-btn ${distChartMode === 'overlay' ? 'active' : ''}`}
                  onClick={() => setDistChartMode('overlay')}
                >
                  Observed vs. Normal Fit
                </button>
                <button
                  className={`tab-btn ${distChartMode === 'zcurve' ? 'active' : ''}`}
                  onClick={() => setDistChartMode('zcurve')}
                >
                  Standard Normal Z-Curve
                </button>
              </div>
            </div>

            {distChartMode === 'overlay' ? (
              <NormalityOverlayChart curve={normData.distribution_curve} />
            ) : (
              <StandardNormalZChart curve={normData.standard_normal_curve} zScore={normData.z_score_calc.z_score} />
            )}

            <h4 style={{ margin: '18px 0 8px', fontSize: '14px' }}>Empirical Rule (68% – 95% – 99.7%) vs. Actual Coverage</h4>
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Interval</th>
                    <th>Numeric Bounds</th>
                    <th>Theoretical Normal %</th>
                    <th>Actual Observed %</th>
                    <th>Deviation</th>
                  </tr>
                </thead>
                <tbody>
                  {normData.empirical_rule.map((row) => (
                    <tr key={row.band}>
                      <td><strong>{row.band}</strong></td>
                      <td className="mono">[{row.lower_bound.toLocaleString()}, {row.upper_bound.toLocaleString()}]</td>
                      <td className="mono">{row.theoretical_pct.toFixed(2)}%</td>
                      <td><span className="badge badge-blue">{row.actual_pct.toFixed(2)}%</span></td>
                      <td className="mono">{row.difference_pct > 0 ? `+${row.difference_pct.toFixed(2)}%` : `${row.difference_pct.toFixed(2)}%`}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
