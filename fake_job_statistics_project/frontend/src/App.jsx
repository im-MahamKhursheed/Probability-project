import React, { useEffect, useState, useCallback } from 'react';
import {
  LayoutDashboard,
  BarChart3,
  Sigma,
  Table2,
  Menu,
  X,
} from 'lucide-react';
import { api } from './services/api';
import OverviewPage from './pages/OverviewPage';
import DescriptivePage from './pages/DescriptivePage';
import ProbabilityPage from './pages/ProbabilityPage';
import ExplorerPage from './pages/ExplorerPage';

const NAV_ITEMS = [
  { id: 'overview', label: 'Overview', subtitle: 'Research objective, class balance & key statistical findings', icon: LayoutDashboard },
  { id: 'descriptive', label: 'Descriptive Statistics', subtitle: 'Central tendency, dispersion, histograms & box plots', icon: BarChart3 },
  { id: 'probability', label: 'Probability & Bayes', subtitle: "Conditional probability, Bayes' Theorem, probability laws & Z-scores", icon: Sigma },
  { id: 'explorer', label: 'Dataset Explorer', subtitle: 'Raw CSV dataset table viewer (17,880 rows × 18 columns)', icon: Table2 },
];

export default function App() {
  const [activePage, setActivePage] = useState('overview');
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [overview, setOverview] = useState(null);
  const [chartBayes, setChartBayes] = useState(null);
  const [dataReady, setDataReady] = useState(false);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  const loadCoreData = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [h, ov, bayes] = await Promise.all([
        api.getHealth(),
        api.getOverview(),
        api.getBayesianCharts(),
      ]);
      setDataReady(h?.status === 'ok');
      setOverview(ov);
      setChartBayes(bayes);
    } catch (err) {
      setDataReady(false);
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadCoreData();
  }, [loadCoreData]);

  const currentNav = NAV_ITEMS.find((n) => n.id === activePage) || NAV_ITEMS[0];

  const handleSelectPage = (id) => {
    setActivePage(id);
    setSidebarOpen(false);
  };

  return (
    <div className="app-shell">
      <aside className={`sidebar ${sidebarOpen ? 'open' : ''}`}>
        <div className="sidebar-brand">
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
            <span className="brand-badge">Bayesian Study</span>
            <button
              className="mobile-menu-btn"
              onClick={() => setSidebarOpen(false)}
              style={{ background: 'transparent', borderColor: '#334155', color: '#cbd5e1' }}
              aria-label="Close navigation"
            >
              <X size={16} />
            </button>
          </div>
          <h1>Fake Job Posting Statistical Analysis</h1>
          <p>Probability &amp; Statistics Platform</p>
        </div>

        <nav className="sidebar-nav">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            return (
              <button
                key={item.id}
                className={`nav-item ${activePage === item.id ? 'active' : ''}`}
                onClick={() => handleSelectPage(item.id)}
              >
                <Icon size={17} />
                <span>{item.label}</span>
              </button>
            );
          })}
        </nav>

        <div className="sidebar-footer">
          <div className="status-pill">
            <span className={`status-dot ${dataReady ? '' : 'offline'}`} />
            {dataReady && overview
              ? `Live Dataset · ${overview.class_distribution.total_postings.toLocaleString()} Postings`
              : 'Loading Dataset...'}
          </div>
        </div>
      </aside>

      <div className="main-area">
        <header className="topbar">
          <div style={{ display: 'flex', alignItems: 'center', gap: '12px' }}>
            <button className="mobile-menu-btn" onClick={() => setSidebarOpen(true)} aria-label="Open navigation">
              <Menu size={18} />
            </button>
            <div>
              <h2 className="topbar-title">{currentNav.label}</h2>
              <p className="topbar-subtitle">{currentNav.subtitle}</p>
            </div>
          </div>
          <span className="badge badge-blue">
            {overview
              ? `Observed Sample: N = ${overview.class_distribution.total_postings.toLocaleString()}`
              : 'Observed Sample'}
          </span>
        </header>

        <main className="content-container">
          {activePage === 'overview' && (
            <OverviewPage
              overview={overview}
              chartBayes={chartBayes}
              loading={loading}
              error={error}
              onRetry={loadCoreData}
              onNavigate={handleSelectPage}
            />
          )}
          {activePage === 'descriptive' && <DescriptivePage />}
          {activePage === 'probability' && <ProbabilityPage />}
          {activePage === 'explorer' && <ExplorerPage overview={overview} />}
        </main>
      </div>
    </div>
  );
}
