import React, { useState } from 'react';
import { Link } from 'react-router-dom';
import { useQuery } from '@tanstack/react-query';
import { api } from '../api/client';
import { Check } from 'lucide-react';

export const ReviewQueuePage: React.FC = () => {
  const { data: queue, isLoading, refetch } = useQuery({
    queryKey: ['reviewQueue'],
    queryFn: api.getReviewQueue,
  });

  const [notesByQueue, setNotesByQueue] = useState<Record<string, string>>({});
  const [decisionSuccess, setDecisionSuccess] = useState<string | null>(null);

  const handleDecision = async (queueId: string, decision: 'APPROVE_RESTRICTION' | 'DISMISS' | 'ESCALATE') => {
    try {
      const reviewerNotes = notesByQueue[queueId] || `Adjudicated as ${decision}`;
      const res = await api.submitReviewDecision(queueId, {
        decision,
        reviewer_notes: reviewerNotes,
        reviewer_id: 'analyst_lead',
      });
      setDecisionSuccess(`Case ${queueId} updated to ${res.status}`);
      refetch();
    } catch (err: any) {
      alert(`Error submitting decision: ${err.message}`);
    }
  };

  const statusBadge = (status: string) => {
    switch (status) {
      case 'APPROVED':
        return 'bg-rose-500/15 text-rose-300 border-rose-500/30';
      case 'DISMISSED':
        return 'bg-slate-700/40 text-slate-300 border-slate-600/40';
      case 'ESCALATED':
        return 'bg-purple-500/15 text-purple-300 border-purple-500/30';
      default:
        return 'bg-emerald-500/15 text-emerald-300 border-emerald-500/30';
    }
  };

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-2xl font-bold tracking-tight text-slate-100">Human-in-the-Loop Review Queue</h2>
        <p className="text-sm text-slate-400">
          Enforce human oversight for all high-impact actions. Agents only recommend; human analysts make binding decisions.
        </p>
      </div>

      {decisionSuccess && (
        <div className="bg-emerald-950/40 border border-emerald-800/60 p-3 rounded-xl text-xs text-emerald-300 font-medium flex items-center justify-between">
          <span>{decisionSuccess}</span>
          <button onClick={() => setDecisionSuccess(null)} className="text-slate-400 hover:text-slate-200">
            &times;
          </button>
        </div>
      )}

      <div className="grid grid-cols-1 gap-4">
        {isLoading ? (
          <div className="p-12 text-center text-xs text-slate-500 bg-slate-900 border border-slate-800 rounded-xl">
            Loading review queue items...
          </div>
        ) : (
          queue?.map((item) => (
            <div
              key={item.queue_id}
              className="bg-slate-900 border border-slate-800 rounded-xl p-5 flex flex-col gap-4"
            >
              <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
                <div className="space-y-1.5 flex-1">
                  <div className="flex flex-wrap items-center gap-2.5">
                    <span className="font-mono text-xs text-slate-400">{item.queue_id}</span>
                    <span className="font-semibold text-slate-200 text-sm">Target User #{item.user_id}</span>
                    <span className="px-2 py-0.5 rounded-full text-[10px] font-bold bg-rose-500/10 text-rose-400 border border-rose-500/20">
                      Risk: {(item.risk_score * 100).toFixed(1)}%
                    </span>
                    <span className="px-2 py-0.5 rounded-full text-[10px] font-medium bg-amber-500/10 text-amber-300 border border-amber-500/20">
                      Rec: {item.recommended_action}
                    </span>
                    <span className={`px-2 py-0.5 rounded-full text-[10px] font-bold border ${statusBadge(item.status)}`}>
                      {item.status}
                    </span>
                  </div>

                  <div className="flex flex-wrap gap-2 text-xs text-slate-400">
                    {item.top_flags.map((flag, idx) => (
                      <span key={idx} className="bg-slate-950 border border-slate-800 px-2 py-0.5 rounded text-[11px]">
                        {flag}
                      </span>
                    ))}
                  </div>

                  <div className="text-[11px] text-slate-500">Submitted: {new Date(item.submitted_at).toLocaleString()}</div>
                </div>

                {/* Action Buttons */}
                <div className="flex flex-wrap items-center gap-2 self-end md:self-center">
                  <Link
                    to={`/investigate?target_id=${item.user_id}&case_id=${encodeURIComponent(item.case_id)}`}
                    className="px-3 py-1.5 bg-slate-800 hover:bg-slate-700 text-slate-300 text-xs rounded-lg font-medium transition-all"
                  >
                    Inspect Dossier
                  </Link>
                  <button
                    onClick={() => handleDecision(item.queue_id, 'DISMISS')}
                    className="px-3 py-1.5 bg-slate-800 hover:bg-slate-700 text-slate-300 text-xs rounded-lg font-medium transition-all"
                  >
                    Dismiss
                  </button>
                  <button
                    onClick={() => handleDecision(item.queue_id, 'APPROVE_RESTRICTION')}
                    className="px-4 py-1.5 bg-rose-600 hover:bg-rose-500 text-white text-xs rounded-lg font-bold transition-all shadow-sm flex items-center gap-1.5"
                  >
                    <Check className="w-3.5 h-3.5" />
                    <span>Enforce Restriction</span>
                  </button>
                </div>
              </div>

              <input
                type="text"
                placeholder="Optional analyst rationale / audit note..."
                value={notesByQueue[item.queue_id] || ''}
                onChange={(e) => setNotesByQueue((prev) => ({ ...prev, [item.queue_id]: e.target.value }))}
                className="w-full bg-slate-950 border border-slate-800 rounded-lg px-3 py-1.5 text-xs text-slate-300 placeholder-slate-600 focus:outline-none focus:border-emerald-500"
              />
            </div>
          ))
        )}
      </div>
    </div>
  );
};
