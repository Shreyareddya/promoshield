import React, { useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { api } from '../api/client';
import { AlertCircle, RefreshCw, ShieldCheck, TrendingUp } from 'lucide-react';

export const MonitoringPage: React.FC = () => {
  const [refreshing, setRefreshing] = useState(false);
  const { data: drift, isLoading, refetch } = useQuery({
    queryKey: ['monitoringDrift'],
    queryFn: () => api.getMonitoringDrift(false),
  });

  const handleRefresh = async () => {
    setRefreshing(true);
    try {
      await api.getMonitoringDrift(true);
      await refetch();
    } finally {
      setRefreshing(false);
    }
  };

  const totalFeatures = drift?.feature_drift.length ?? 0;
  const driftedCount = drift?.feature_drift.filter((f) => f.drift_detected).length ?? 0;
  const alertCount = drift?.adwin_alerts.length ?? 0;
  const scorePsi = drift?.score_psi ?? 0;

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
        <div>
          <h2 className="text-2xl font-bold tracking-tight text-slate-100">Continuous Drift & Anomaly Monitoring</h2>
          <p className="text-sm text-slate-400">
            Real-time tracking of Population Stability Index (PSI), Kolmogorov-Smirnov (KS) feature drift, and streaming concept drift (River ADWIN).
          </p>
        </div>

        <button
          onClick={handleRefresh}
          disabled={refreshing}
          className="inline-flex items-center gap-2 px-4 py-1.5 bg-slate-800 hover:bg-slate-700 disabled:opacity-50 text-slate-200 text-xs font-semibold rounded-lg border border-slate-700 transition-all self-start"
        >
          <RefreshCw className={`w-3.5 h-3.5 ${refreshing ? 'animate-spin' : ''}`} />
          <span>{refreshing ? 'Recomputing...' : 'Recompute Drift'}</span>
        </button>
      </div>

      {/* Metric Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
        <div className="bg-slate-900 border border-slate-800 rounded-xl p-5">
          <div className="flex items-center justify-between mb-2">
            <span className="text-xs text-slate-500 font-medium">Risk Score PSI</span>
            <ShieldCheck className={`w-4 h-4 ${scorePsi >= 0.25 ? 'text-rose-400' : scorePsi >= 0.1 ? 'text-amber-400' : 'text-emerald-400'}`} />
          </div>
          <div className="text-2xl font-bold text-slate-100">{scorePsi.toFixed(4)}</div>
          <div className={`text-[11px] mt-1 ${scorePsi >= 0.25 ? 'text-rose-400' : scorePsi >= 0.1 ? 'text-amber-400' : 'text-emerald-400'}`}>
            {scorePsi >= 0.25
              ? 'Status: Severe Shift (Labeled vs Unlabeled Batch)'
              : scorePsi >= 0.1
              ? 'Status: Moderate Shift (>= 0.10 threshold)'
              : 'Status: Stable (< 0.10 threshold)'}
          </div>
        </div>

        <div className="bg-slate-900 border border-slate-800 rounded-xl p-5">
          <div className="flex items-center justify-between mb-2">
            <span className="text-xs text-slate-500 font-medium">Monitored Features</span>
            <TrendingUp className="w-4 h-4 text-cyan-400" />
          </div>
          <div className="text-2xl font-bold text-slate-100">
            {totalFeatures - driftedCount} / {totalFeatures} Stable
          </div>
          <div className="text-[11px] text-slate-500 mt-1">
            {driftedCount} feature(s) flagged via PSI &ge; 0.10 or KS &ge; 0.15
          </div>
        </div>

        <div className="bg-slate-900 border border-slate-800 rounded-xl p-5">
          <div className="flex items-center justify-between mb-2">
            <span className="text-xs text-slate-500 font-medium">River ADWIN Stream Alerts</span>
            <AlertCircle className={`w-4 h-4 ${alertCount > 0 ? 'text-amber-400' : 'text-emerald-400'}`} />
          </div>
          <div className="text-2xl font-bold text-slate-100">{alertCount} Active Alerts</div>
          <div className="text-[11px] text-slate-500 mt-1">Adaptive windowing (delta = 0.002)</div>
        </div>
      </div>

      {/* River ADWIN Alerts Panel */}
      {drift && drift.adwin_alerts.length > 0 && (
        <div className="bg-slate-900 border border-amber-800/40 rounded-xl overflow-hidden">
          <div className="p-4 border-b border-slate-800 flex items-center justify-between">
            <h3 className="font-semibold text-sm text-amber-300">River ADWIN Concept Drift Alerts</h3>
            <span className="text-[11px] text-slate-400 font-mono">Stream: Labeled Baseline &rarr; 2.96M Unlabeled Batch</span>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs text-slate-300">
              <thead className="bg-slate-950 text-slate-400 uppercase text-[10px] tracking-wider border-b border-slate-800">
                <tr>
                  <th className="py-2.5 px-4">Stream</th>
                  <th className="py-2.5 px-4">Detector</th>
                  <th className="py-2.5 px-4 text-right">Baseline Mean</th>
                  <th className="py-2.5 px-4 text-right">Current Mean</th>
                  <th className="py-2.5 px-4 text-right">Triggers</th>
                  <th className="py-2.5 px-4 text-center">Severity</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60 font-mono">
                {drift.adwin_alerts.map((a: any, idx: number) => (
                  <tr key={idx} className="hover:bg-slate-800/30">
                    <td className="py-2.5 px-4 text-slate-200 font-sans font-medium">{a.stream}</td>
                    <td className="py-2.5 px-4 text-slate-400 font-sans">{a.detector}</td>
                    <td className="py-2.5 px-4 text-right">{Number(a.baseline_mean).toFixed(4)}</td>
                    <td className="py-2.5 px-4 text-right text-amber-300">{Number(a.current_mean).toFixed(4)}</td>
                    <td className="py-2.5 px-4 text-right">{a.alert_count}</td>
                    <td className="py-2.5 px-4 text-center">
                      <span className="px-2 py-0.5 rounded-full text-[10px] font-sans font-medium bg-amber-500/20 text-amber-300">
                        {a.severity}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Feature Drift Table */}
      <div className="bg-slate-900 border border-slate-800 rounded-xl overflow-hidden">
        <div className="p-4 border-b border-slate-800 flex items-center justify-between">
          <h3 className="font-semibold text-sm text-slate-200">Feature Distribution Stability Matrix</h3>
          {drift?.timestamp && (
            <span className="text-[11px] text-slate-500 font-mono">
              Updated: {new Date(drift.timestamp).toLocaleString()}
            </span>
          )}
        </div>

        {isLoading ? (
          <div className="p-8 text-center text-xs text-slate-500">Loading drift metrics...</div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs text-slate-300">
              <thead className="bg-slate-950 text-slate-400 uppercase text-[10px] tracking-wider border-b border-slate-800">
                <tr>
                  <th className="py-3 px-4">Feature Identifier</th>
                  <th className="py-3 px-4 text-right">PSI Score</th>
                  <th className="py-3 px-4 text-right">KS Statistic</th>
                  <th className="py-3 px-4 text-center">Drift Flag</th>
                  <th className="py-3 px-4 text-center">Severity</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60 font-mono">
                {drift?.feature_drift.map((f, idx) => (
                  <tr key={idx} className="hover:bg-slate-800/30">
                    <td className="py-3 px-4 text-slate-200 font-sans font-medium">{f.feature_name}</td>
                    <td className="py-3 px-4 text-right">{f.psi_score.toFixed(4)}</td>
                    <td className="py-3 px-4 text-right">{f.ks_statistic.toFixed(4)}</td>
                    <td className="py-3 px-4 text-center">
                      <span
                        className={`px-2 py-0.5 rounded-full text-[10px] font-sans font-medium ${
                          f.drift_detected ? 'bg-rose-500/20 text-rose-300' : 'bg-emerald-500/20 text-emerald-300'
                        }`}
                      >
                        {f.drift_detected ? 'DRIFT' : 'NORMAL'}
                      </span>
                    </td>
                    <td className="py-3 px-4 text-center">
                      <span className="text-[10px] text-slate-400 font-sans">{f.severity}</span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
};
