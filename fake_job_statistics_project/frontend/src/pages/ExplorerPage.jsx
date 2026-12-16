import React, { useEffect, useState, useCallback } from 'react';
import { ChevronLeft, ChevronRight } from 'lucide-react';
import { api } from '../services/api';
import { LoadingState, ErrorState, EmptyState } from '../components/StatusViews';

export default function ExplorerPage({ overview }) {
  const [preview, setPreview] = useState(null);
  const [page, setPage] = useState(1);
  const [pageSize, setPageSize] = useState(20);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  const loadRawCsv = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await api.getPreview({
        page,
        pageSize,
        rawCsv: true,
      });
      setPreview(res);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }, [page, pageSize]);

  useEffect(() => {
    loadRawCsv();
  }, [loadRawCsv]);

  const info = overview?.dataset_info;
  const columns = preview?.columns || [];

  return (
    <div className="card">
      <div className="card-header" style={{ alignItems: 'center', flexWrap: 'wrap' }}>
        <div>
          <h3 className="card-title">Raw Dataset Table (`fake_job_postings.csv`)</h3>
          <p className="card-subtitle">
            Direct view of the underlying {info ? `${info.rows.toLocaleString()} rows × ${info.columns} columns` : '17,880 rows × 18 columns'} CSV table
          </p>
        </div>

        <div className="field-group" style={{ maxWidth: '150px', flex: '0 0 auto' }}>
          <label>Rows per page</label>
          <select
            className="select"
            value={pageSize}
            onChange={(e) => {
              setPageSize(Number(e.target.value));
              setPage(1);
            }}
          >
            <option value={15}>15</option>
            <option value={20}>20</option>
            <option value={50}>50</option>
            <option value={100}>100</option>
          </select>
        </div>
      </div>

      {error && <ErrorState message={error} onRetry={loadRawCsv} />}
      {loading && <LoadingState message="Loading CSV records..." />}

      {!loading && !error && preview && (
        <>
          {preview.records.length === 0 ? (
            <EmptyState />
          ) : (
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    {columns.map((col) => (
                      <th key={col} className="mono">{col}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {preview.records.map((row, idx) => (
                    <tr key={row.job_id ?? idx}>
                      {columns.map((col) => {
                        const val = row[col];
                        if (col === 'fraudulent') {
                          return (
                            <td key={col}>
                              <span className={`badge ${val === 1 ? 'badge-crimson' : 'badge-teal'}`}>
                                {val}
                              </span>
                            </td>
                          );
                        }
                        return (
                          <td
                            key={col}
                            className={`csv-cell ${typeof val === 'number' ? 'mono' : ''}`}
                            title={val !== null && val !== undefined ? String(val) : ''}
                          >
                            {val === null || val === undefined ? <span style={{ color: '#94a3b8' }}>NULL</span> : String(val)}
                          </td>
                        );
                      })}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}

          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginTop: '14px', flexWrap: 'wrap', gap: '10px' }}>
            <span style={{ fontSize: '13px', color: 'var(--text-muted)' }}>
              Page <strong>{preview.page.toLocaleString()}</strong> of <strong>{preview.total_pages.toLocaleString()}</strong> ({preview.total_records.toLocaleString()} total rows)
            </span>
            <div style={{ display: 'flex', gap: '8px' }}>
              <button className="btn" disabled={preview.page <= 1} onClick={() => setPage((p) => p - 1)}>
                <ChevronLeft size={15} /> Previous
              </button>
              <button className="btn" disabled={preview.page >= preview.total_pages} onClick={() => setPage((p) => p + 1)}>
                Next <ChevronRight size={15} />
              </button>
            </div>
          </div>
        </>
      )}
    </div>
  );
}
