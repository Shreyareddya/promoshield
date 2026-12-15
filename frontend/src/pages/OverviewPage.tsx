import React from 'react';
import { useQuery } from '@tanstack/react-query';
import { api } from '../api/client';
import { Users, AlertTriangle, ShieldCheck, Network, Activity } from 'lucide-react';
import { ResponsiveContainer, BarChart, Bar, XAxis, YAxis, Tooltip, CartesianGrid } from 'recharts';
import { useTheme } from '../theme/ThemeContext';

export const OverviewPage: React.FC = () => {
  const { palette } = useTheme();
  const { data: modelInfo, isLoading: loadingModel } = useQuery({
    queryKey: ['modelInfo'],
    queryFn: api.getModelInfo,
  });

  const { data: triage, isLoading: loadingTriage } = useQuery({
    queryKey: ['triageSummary'],
    queryFn: () => api.getTriage(10),
  });

  const kpis = [
    { label: 'Total Analyzed Users', value: '3,267,961', sub: '90.65% Unlabeled / Graph Only', icon: Users, color: 'text-blue-400' },
    { label: 'Verified Fraud Accounts', value: '68,533', sub: '22.42% of Labeled Set', icon: AlertTriangle, color: 'text-rose-400' },
    { label: 'Collusive Communities', value: '199,500', sub: 'Pruned Multi-Relation Louvain', icon: Network, color: 'text-purple-400' },
    { label: 'Production PR-AUC (OOF)', value: modelInfo ? `${modelInfo.validation_pr_auc.toFixed(4)}` : '0.6934', sub: 'Strict Leakage-Free Baseline', icon: ShieldCheck, color: 'text-emerald-400' },
  ];

  const relationData = [
    { name: 'r6 (Device/Wi-Fi)', percentage: 73.95, edges: '7.40M' },
    { name: 'r4 (Secondary)', percentage: 38.41, edges: '3.85M' },
    { name: 'r7 (Structural)', percentage: 8.55, edges: '0.86M' },
    { name: 'r8 (Behavioral)', percentage: 5.82, edges: '0.58M' },
    { name: 'r1 (Entity/Pay)', percentage: 5.52, edges: '0.55M' },
  ];

  return (
    <div className="space-y-6">
      {/* Page Header */}
      <div>
        <h2 className="text-2xl font-bold tracking-tight text-slate-100">Platform Overview</h2>
        <p className="text-sm text-slate-400">
          Real-time behavioral graph analytics, collusion topologies, and active detection models.
        </p>
      </div>

      {/* KPI Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        {kpis.map((kpi) => {
          const Icon = kpi.icon;
          return (
            <div key={kpi.label} className="bg-slate-900 border border-slate-800 rounded-xl p-5 flex flex-col justify-between">
              <div className="flex items-center justify-between mb-3">
                <span className="text-xs font-medium text-slate-400">{kpi.label}</span>
                <Icon className={`w-4 h-4 ${kpi.color}`} />
              </div>
              <div>
                <div className="text-2xl font-bold text-slate-100">{kpi.value}</div>
                <div className="text-[11px] text-slate-500 mt-1">{kpi.sub}</div>
              </div>
            </div>
          );
        })}
      </div>

      {/* Charts Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Graph Relation Sparsity */}
        <div className="bg-slate-900 border border-slate-800 rounded-xl p-5">
          <div className="flex items-center justify-between mb-4">
            <div>
              <h3 className="font-semibold text-slate-200 text-sm">Relational Graph Edge Coverage</h3>
              <p className="text-xs text-slate-500">Distribution of 10.01M pair-wise links across 8 relation types</p>
            </div>
            <Activity className="w-4 h-4 text-emerald-400" />
          </div>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={relationData} layout="vertical" margin={{ top: 5, right: 30, left: 40, bottom: 5 }}>
                <CartesianGrid strokeDasharray="3 3" stroke={palette.chartGrid} />
                <XAxis type="number" unit="%" stroke={palette.chartAxis} />
                <YAxis dataKey="name" type="category" stroke={palette.chartAxis} tick={{ fontSize: 12 }} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: palette.chartTooltipBg,
                    borderColor: palette.chartTooltipBorder,
                    color: palette.chartTooltipText,
                  }}
                  formatter={(val: any) => [`${val}%`, 'Coverage']}
                />
                <Bar dataKey="percentage" fill={palette.barPrimary} radius={[0, 4, 4, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Top Risky Accounts */}
        <div className="bg-slate-900 border border-slate-800 rounded-xl p-5 flex flex-col justify-between">
          <div>
            <div className="flex items-center justify-between mb-4">
              <div>
                <h3 className="font-semibold text-slate-200 text-sm">Priority Collusion Triage</h3>
                <p className="text-xs text-slate-500">Highest risk accounts ranked by calibrated probability</p>
              </div>
              <span className="text-xs px-2.5 py-1 bg-rose-500/10 text-rose-400 border border-rose-500/20 rounded-full font-medium">
                Live Queue
              </span>
            </div>

            {loadingTriage ? (
              <div className="text-center py-12 text-xs text-slate-500">Loading triage queue...</div>
            ) : (
              <div className="divide-y divide-slate-800/80">
                {triage?.users.slice(0, 5).map((u) => (
                  <div key={u.user_id} className="py-2.5 flex items-center justify-between">
                    <div>
                      <div className="text-sm font-medium text-slate-200">User #{u.user_id}</div>
                      <div className="text-xs text-slate-500">Degree: {u.degree} | Comm: {u.community_id}</div>
                    </div>
                    <div className="text-right">
                      <div className="text-sm font-bold text-rose-400">{(u.calibrated_risk_score * 100).toFixed(1)}%</div>
                      <div className="text-[11px] text-slate-400">{u.recommended_action}</div>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>

          <div className="pt-4 border-t border-slate-800 text-right">
            <a href="/triage" className="text-xs text-emerald-400 hover:text-emerald-300 font-medium">
              View All Triage Records &rarr;
            </a>
          </div>
        </div>
      </div>
    </div>
  );
};
