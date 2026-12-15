import React from 'react';
import { useQuery } from '@tanstack/react-query';
import { api } from '../api/client';
import { ListOrdered, Bot, AlertTriangle, Filter } from 'lucide-react';
import { useNavigate } from 'react-router-dom';

export const TriagePage: React.FC = () => {
  const navigate = useNavigate();
  const { data: triage, isLoading } = useQuery({
    queryKey: ['triageFull'],
    queryFn: () => api.getTriage(50),
  });

  const handleInvestigate = (userId: number) => {
    navigate(`/investigate?target_id=${userId}&target_type=user`);
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
        <div>
          <h2 className="text-2xl font-bold tracking-tight text-slate-100">Batch Collusion Triage</h2>
          <p className="text-sm text-slate-400">
            Automated ranking of high-risk users and communities with one-click multi-agent dispatch.
          </p>
        </div>

        <div className="flex items-center gap-2">
          <span className="text-xs px-3 py-1.5 bg-slate-900 border border-slate-800 rounded-lg text-slate-400 flex items-center gap-2">
            <Filter className="w-3.5 h-3.5" />
            <span>Showing Top 50 Ranked</span>
          </span>
        </div>
      </div>

      <div className="bg-slate-900 border border-slate-800 rounded-xl overflow-hidden">
        {isLoading ? (
          <div className="p-12 text-center text-xs text-slate-500">Loading priority triage queue...</div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs text-slate-300">
              <thead className="bg-slate-950 text-slate-400 uppercase text-[10px] tracking-wider border-b border-slate-800">
                <tr>
                  <th className="py-3 px-4">User ID</th>
                  <th className="py-3 px-4">Community</th>
                  <th className="py-3 px-4">Degree</th>
                  <th className="py-3 px-4">Activity Count</th>
                  <th className="py-3 px-4 text-right">Risk Score</th>
                  <th className="py-3 px-4">Action Rec</th>
                  <th className="py-3 px-4 text-center">Dispatch</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60">
                {triage?.users.map((u) => (
                  <tr key={u.user_id} className="hover:bg-slate-800/40 transition-colors">
                    <td className="py-3 px-4 font-semibold text-slate-200">
                      <a href={`/user-lookup?id=${u.user_id}`} className="hover:text-emerald-400 hover:underline">
                        #{u.user_id}
                      </a>
                    </td>
                    <td className="py-3 px-4 text-slate-400">
                      {u.community_id ? (
                        <a href={`/communities?id=${u.community_id}`} className="text-purple-400 hover:underline">
                          Comm {u.community_id}
                        </a>
                      ) : (
                        '--'
                      )}
                    </td>
                    <td className="py-3 px-4 text-slate-300">{u.degree}</td>
                    <td className="py-3 px-4 text-slate-300">{u.transaction_count}</td>
                    <td className="py-3 px-4 text-right font-mono font-bold text-rose-400">
                      {(u.calibrated_risk_score * 100).toFixed(1)}%
                    </td>
                    <td className="py-3 px-4">
                      <span className="px-2 py-0.5 rounded-full text-[10px] bg-amber-500/10 text-amber-300 border border-amber-500/20 font-medium">
                        {u.recommended_action}
                      </span>
                    </td>
                    <td className="py-3 px-4 text-center">
                      <button
                        onClick={() => handleInvestigate(u.user_id)}
                        className="inline-flex items-center gap-1.5 px-3 py-1 bg-emerald-600 hover:bg-emerald-500 text-slate-950 font-semibold text-[11px] rounded-md transition-all shadow-sm"
                      >
                        <Bot className="w-3.5 h-3.5" />
                        <span>Investigate</span>
                      </button>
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
