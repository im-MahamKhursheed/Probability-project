import React from 'react';
import { AlertTriangle, Inbox } from 'lucide-react';

export function LoadingState({ message = 'Computing statistical analysis...' }) {
  return (
    <div className="card">
      <div className="loading-box">
        <div className="spinner" />
        <span>{message}</span>
      </div>
    </div>
  );
}

export function ErrorState({ message, onRetry }) {
  return (
    <div className="callout callout-error" style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: '12px' }}>
      <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
        <AlertTriangle size={18} />
        <div>
          <strong>Unable to complete request:</strong> {message}
        </div>
      </div>
      {onRetry && (
        <button className="btn" onClick={onRetry}>
          Retry
        </button>
      )}
    </div>
  );
}

export function EmptyState({ title = 'No matching records', description = 'Try adjusting your search or filter criteria.' }) {
  return (
    <div className="loading-box" style={{ flexDirection: 'column', gap: '6px' }}>
      <Inbox size={26} />
      <strong>{title}</strong>
      <span>{description}</span>
    </div>
  );
}
