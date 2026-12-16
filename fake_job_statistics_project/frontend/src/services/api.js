const API_BASE = import.meta.env.VITE_API_BASE_URL || '/api';

async function request(path, options = {}) {
  let response;
  try {
    response = await fetch(`${API_BASE}${path}`, {
      headers: {
        'Content-Type': 'application/json',
        ...(options.headers || {}),
      },
      ...options,
    });
  } catch {
    throw new Error('Unable to reach the statistical analysis service. Please ensure the application is running and try again.');
  }

  let payload = null;
  try {
    payload = await response.json();
  } catch {
    payload = null;
  }

  if (!response.ok) {
    const detail = payload?.detail || 'Unable to compute the requested statistical summary.';
    throw new Error(detail);
  }
  return payload;
}

export const api = {
  getHealth: () => request('/health'),
  getOverview: () => request('/dataset/overview'),
  getColumns: () => request('/dataset/columns'),
  getPreview: ({ page = 1, pageSize = 15, search = '', fraudulent = '', sortBy = 'job_id', sortOrder = 'asc', rawCsv = false }) => {
    const params = new URLSearchParams({
      page: String(page),
      page_size: String(pageSize),
      search,
      sort_by: sortBy,
      sort_order: sortOrder,
      raw_csv: String(rawCsv),
    });
    if (fraudulent !== '' && fraudulent !== null && fraudulent !== undefined) {
      params.set('fraudulent', String(fraudulent));
    }
    return request(`/dataset/preview?${params.toString()}`);
  },
  getDescriptiveStats: () => request('/statistics/descriptive'),
  getMissingValues: () => request('/statistics/missing-values'),
  getConditionalProbabilities: () => request('/probability/conditional'),
  getProbabilityLaws: ({ eventAKey, eventAValue, eventBKey, eventBValue }) => {
    const params = new URLSearchParams({
      event_a_key: eventAKey,
      event_a_value: eventAValue,
      event_b_key: eventBKey,
      event_b_value: eventBValue,
    });
    return request(`/probability/laws?${params.toString()}`);
  },
  getDistributionNormality: (column, xValue = null) => {
    const params = new URLSearchParams({ column });
    if (xValue !== null && xValue !== '' && !Number.isNaN(Number(xValue))) {
      params.set('x_value', String(xValue));
    }
    return request(`/statistics/distribution-normality?${params.toString()}`);
  },
  getBayesianFeatures: () => request('/bayesian/features'),
  getBayesianSummary: () => request('/bayesian/summary'),
  calculateBayes: (featureKey, observedValue) =>
    request('/bayesian/calculate', {
      method: 'POST',
      body: JSON.stringify({
        feature_key: featureKey,
        observed_value: observedValue,
      }),
    }),
  getDistributionCharts: () => request('/visualizations/distribution'),
  getConditionalCharts: () => request('/visualizations/conditional'),
  getBayesianCharts: () => request('/visualizations/bayesian'),
};
