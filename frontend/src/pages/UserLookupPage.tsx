import React, { useState } from 'react';
import { useSearchParams } from 'react-router-dom';
import { useQuery } from '@tanstack/react-query';
import { api } from '../api/client';
import { UserCheck, ShieldAlert, Cpu, Network, ArrowUpRight, ArrowDownRight } from 'lucide-react';
import { ResponsiveContainer, BarChart, Bar, XAxis, YAxis, Tooltip, CartesianGrid, Cell } from 'recharts';
import { useTheme } from '../theme/ThemeContext';

export const UserLookupPage: React.FC = () => {
  const { palette } = useTheme();
  const [searchParams, setSearchParams] = useSearchParams();
  const initialId = searchParams.get('id') || '2';
  const [userId, setUserId] = useState(initialId);
  const [activeQueryId, setActiveQueryId] = useState(Number(initialId) || 2);

  const { data: profile, isLoading: loadingProfile } = useQuery({
    queryKey: ['userProfile', activeQueryId],
    queryFn: () => api.getUserProfile(activeQueryId),
  });

  const { data: score, isLoading: loadingScore } = useQuery({
    queryKey: ['userScore', activeQueryId],
    queryFn: () => api.getUserScore(activeQueryId),
  });

  const { data: explanation, isLoading: loadingExplanation } = useQuery({
    queryKey: ['userExplanation', activeQueryId],
    queryFn: () => api.getUserExplanation(activeQueryId),
  });

  const handleSearch = (e: React.FormEvent) => {
    e.preventDefault();
    const parsed = parseInt(userId, 10);
    if (!isNaN(parsed)) {
      setActiveQueryId(parsed);
      setSearchParams({ id: parsed.toString() });
    }
  };

  const getTierColor = (tier?: string) => {
    switch (tier) {
      case 'CRITICAL':
        return 'text-rose-400 bg-rose-500/10 border-rose-500/30';
      case 'HIGH':
        return 'text-amber-400 bg-amber-500/10 border-amber-500/30';
      case 'MEDIUM':
        return 'text-yellow-400 bg-yellow-500/10 border-yellow-500/30';
      default:
        return 'text-emerald-400 bg-emerald-500/10 border-emerald-500/30';
    }
  };

  return (
    <div className="space-y-6">
      {/* Header and Lookup Control */}
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
        <div>
          <h2 className="text-2xl font-bold tracking-tight text-slate-100">User Risk Intelligence</h2>
          <p className="text-sm text-slate-400">
            Calibrated fraud probability, SHAP feature attributions, and entity graph linkages.
          </p>
        </div>

        <form onSubmit={handleSearch} className="flex items-center gap-2">
          <input
            type="number"
            value={userId}
            onChange={(e) => setUserId(e.target.value)}
            className="w-36 bg-slate-900 border border-slate-800 rounded-lg px-3 py-1.5 text-sm text-slate-200 focus:outline-none focus:border-emerald-500"
            placeholder="User ID"
          />
          <button
            type="submit"
            className="px-4 py-1.5 bg-emerald-600 hover:bg-emerald-500 text-slate-950 font-semibold text-xs rounded-lg transition-all"
          >
            Inspect
          </button>
        </form>
      </div>

      {/* Main Score Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Risk Score Card */}
        <div className="bg-slate-900 border border-slate-800 rounded-xl p-6 flex flex-col justify-between">
          <div>
            <div className="flex items-center justify-between mb-4">
              <span className="text-xs font-medium text-slate-400 uppercase tracking-wider">Calibrated Score</span>
              <span className={`px-2.5 py-1 rounded-full text-xs font-bold border ${getTierColor(score?.risk_tier)}`}>
                {score?.risk_tier || 'CALCULATING'}
              </span>
            </div>

            <div className="text-4xl font-black text-slate-100 tracking-tight">
              {score ? `${(score.calibrated_risk_score * 100).toFixed(1)}%` : '--'}
            </div>
            <div className="text-xs text-slate-500 mt-2">
              Uncertainty Interval: &plusmn;{(score?.uncertainty_std ? score.uncertainty_std * 100 : 3.0).toFixed(1)}% (95% CI)
            </div>
          </div>

          <div className="pt-4 border-t border-slate-800 text-[11px] text-slate-500 space-y-1">
            <div>Model: {score?.model_version || 'XGB-v1.0-OOF'}</div>
            <div>{score?.calibration_note || 'Isotonic Calibrated on Val Partition'}</div>
          </div>
        </div>

        {/* Behavioral Summary */}
        <div className="bg-slate-900 border border-slate-800 rounded-xl p-6 flex flex-col justify-between">
          <div>
            <div className="flex items-center justify-between mb-4">
              <span className="text-xs font-medium text-slate-400 uppercase tracking-wider">Behavioral Dynamics</span>
              <UserCheck className="w-4 h-4 text-cyan-400" />
            </div>

            <div className="grid grid-cols-2 gap-3 text-xs">
              <div>
                <span className="text-slate-500">Total Txns:</span>
                <p className="font-semibold text-slate-200 text-sm">{profile?.transaction_count ?? '--'}</p>
              </div>
              <div>
                <span className="text-slate-500">Unique SKUs:</span>
                <p className="font-semibold text-slate-200 text-sm">{profile?.unique_skus ?? '--'}</p>
              </div>
              <div>
                <span className="text-slate-500">Active Days:</span>
                <p className="font-semibold text-slate-200 text-sm">{profile?.active_days ?? '--'}</p>
              </div>
              <div>
                <span className="text-slate-500">Txns / Active Day:</span>
                <p className="font-semibold text-slate-200 text-sm">{profile?.transactions_per_active_day?.toFixed(1) ?? '--'}</p>
              </div>
            </div>
          </div>

          <div className="pt-4 border-t border-slate-800 text-[11px] text-slate-500">
            Entity Diversity: {profile?.relation_diversity ?? 1} relation types active
          </div>
        </div>

        {/* Graph Topological Stats */}
        <div className="bg-slate-900 border border-slate-800 rounded-xl p-6 flex flex-col justify-between">
          <div>
            <div className="flex items-center justify-between mb-4">
              <span className="text-xs font-medium text-slate-400 uppercase tracking-wider">Graph Topology</span>
              <Network className="w-4 h-4 text-purple-400" />
            </div>

            <div className="grid grid-cols-2 gap-3 text-xs">
              <div>
                <span className="text-slate-500">Node Degree:</span>
                <p className="font-semibold text-slate-200 text-sm">{profile?.degree ?? '--'}</p>
              </div>
              <div>
                <span className="text-slate-500">Community ID:</span>
                <p className="font-semibold text-slate-200 text-sm">{profile?.community_id ?? '--'}</p>
              </div>
              <div>
                <span className="text-slate-500">Device Sharing (r6):</span>
                <p className="font-semibold text-slate-200 text-sm">{profile?.r6_tx_count ?? 0} links</p>
              </div>
              <div>
                <span className="text-slate-500">IP Sharing (r1):</span>
                <p className="font-semibold text-slate-200 text-sm">{profile?.r1_tx_count ?? 0} links</p>
              </div>
            </div>
          </div>

          <div className="pt-4 border-t border-slate-800">
            <a
              href={`/communities?id=${profile?.community_id ?? 0}`}
              className="text-xs text-purple-400 hover:text-purple-300 font-medium"
            >
              Explore Community Subgraph &rarr;
            </a>
          </div>
        </div>
      </div>

      {/* SHAP Waterfall Explanation */}
      <div className="bg-slate-900 border border-slate-800 rounded-xl p-5">
        <div className="flex items-center justify-between mb-4">
          <div>
            <h3 className="font-semibold text-slate-200 text-sm">SHAP Attribution Analysis</h3>
            <p className="text-xs text-slate-500">
              Contribution of top behavioral and graph features driving risk deviation from the global baseline ({explanation?.base_value.toFixed(3)})
            </p>
          </div>
          <Cpu className="w-4 h-4 text-emerald-400" />
        </div>

        <div className="h-64">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart
              data={explanation?.top_contributions || []}
              layout="vertical"
              margin={{ top: 5, right: 30, left: 60, bottom: 5 }}
            >
              <CartesianGrid strokeDasharray="3 3" stroke={palette.chartGrid} />
              <XAxis type="number" stroke={palette.chartAxis} />
              <YAxis dataKey="feature" type="category" stroke={palette.chartAxis} tick={{ fontSize: 12 }} />
              <Tooltip
                contentStyle={{
                  backgroundColor: palette.chartTooltipBg,
                  borderColor: palette.chartTooltipBorder,
                  color: palette.chartTooltipText,
                }}
                formatter={(val: any) => [`${Number(val).toFixed(4)}`, 'SHAP Impact']}
              />
              <Bar dataKey="shap_value" radius={[0, 4, 4, 0]}>
                {explanation?.top_contributions.map((entry, index) => (
                  <Cell key={`cell-${index}`} fill={entry.shap_value > 0 ? palette.shapPositive : palette.shapNegative} />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>
    </div>
  );
};
