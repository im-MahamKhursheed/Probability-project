import React from 'react';

export default function ContingencyTable({ table }) {
  if (!table || !table.rows) return null;
  const { rows, totals } = table;

  return (
    <div className="table-wrap">
      <table className="data-table">
        <thead>
          <tr>
            <th>Characteristic Category (X)</th>
            <th>Legitimate (F = 0)</th>
            <th>Fraudulent (F = 1)</th>
            <th>Row Total n(X)</th>
            <th>Fraud Rate P(F|X)</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((row) => (
            <tr key={row.category}>
              <td><strong>{row.category}</strong></td>
              <td className="mono">{row.legitimate_0.toLocaleString()}</td>
              <td className="mono">{row.fraudulent_1.toLocaleString()}</td>
              <td className="mono">{row.row_total.toLocaleString()}</td>
              <td>
                <span className={`badge ${row.fraud_rate_pct > 4.8434 ? 'badge-crimson' : 'badge-teal'}`}>
                  {row.fraud_rate_pct !== null ? `${row.fraud_rate_pct.toFixed(2)}%` : 'Undefined'}
                </span>
              </td>
            </tr>
          ))}
          {totals && (
            <tr style={{ backgroundColor: '#f8fafc', fontWeight: 700 }}>
              <td>Dataset Total</td>
              <td className="mono">{totals.legitimate_0.toLocaleString()}</td>
              <td className="mono">{totals.fraudulent_1.toLocaleString()}</td>
              <td className="mono">{totals.grand_total.toLocaleString()}</td>
              <td className="mono">
                {((totals.fraudulent_1 / totals.grand_total) * 100).toFixed(2)}%
              </td>
            </tr>
          )}
        </tbody>
      </table>
    </div>
  );
}
