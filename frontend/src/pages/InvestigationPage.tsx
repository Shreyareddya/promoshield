import React, { useEffect, useRef, useState } from 'react';
import { Link, useSearchParams } from 'react-router-dom';
import { api, type AgentStreamStep } from '../api/client';
import type { CaseFileResponse } from '../api/types';
import { Bot, CheckCircle2, ArrowRight, Play, AlertTriangle, Loader2 } from 'lucide-react';

export const InvestigationPage: React.FC = () => {
  const [searchParams] = useSearchParams();
  const targetIdParam = searchParams.get('target_id') || '918259';
  const targetTypeParam = (searchParams.get('target_type') as 'user' | 'community') || 'user';
  const caseIdParam = searchParams.get('case_id');

  const [targetInput, setTargetInput] = useState(targetIdParam);
  const [steps, setSteps] = useState<AgentStreamStep[]>([]);
  const [caseFile, setCaseFile] = useState<CaseFileResponse | null>(null);
  const [isRunning, setIsRunning] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const cleanupRef = useRef<(() => void) | null>(null);
  const runCounterRef = useRef(0);

  const launchInvestigation = async (uid: number, tType: 'user' | 'community' = 'user') => {
    const runId = ++runCounterRef.current;
    if (cleanupRef.current) {
      cleanupRef.current();
      cleanupRef.current = null;
    }
    setIsRunning(true);
    setErrorMsg(null);
    setSteps([]);
    setCaseFile(null);

    try {
      const res = await api.investigate(tType, uid);
      if (runCounterRef.current !== runId) {
        return;
      }
      cleanupRef.current = api.streamInvestigation(res.stream_url, {
        onStep: (step) => {
          if (runCounterRef.current === runId) {
            setSteps((prev) => [...prev, step]);
          }
        },
        onComplete: (completedCase) => {
          if (runCounterRef.current === runId) {
            setCaseFile(completedCase);
            setIsRunning(false);
          }
        },
        onError: (err) => {
          if (runCounterRef.current === runId) {
            setErrorMsg(err);
            setIsRunning(false);
          }
        },
      });
    } catch (err: any) {
      if (runCounterRef.current === runId) {
        setErrorMsg(err?.message || 'Failed to launch investigation');
        setIsRunning(false);
      }
    }
  };

  useEffect(() => {
    if (caseIdParam) {
      const runId = ++runCounterRef.current;
      setIsRunning(true);
      api
        .getCaseFile(caseIdParam)
        .then((c) => {
          if (runCounterRef.current !== runId) return;
          setCaseFile(c);
          setSteps([
            {
              agent: 'Supervisor / Orchestrator',
              tool: 'get_case_file',
              status: 'DONE',
              action: `Loaded verified dossier ${c.case_id} for User #${c.user_id}`,
            },
          ]);
        })
        .catch((err) => {
          if (runCounterRef.current === runId) {
            setErrorMsg(err?.message || 'Failed to load case');
          }
        })
        .finally(() => {
          if (runCounterRef.current === runId) {
            setIsRunning(false);
          }
        });
    } else {
      const parsed = parseInt(targetIdParam, 10);
      if (!isNaN(parsed)) {
        launchInvestigation(parsed, targetTypeParam);
      }
    }

    return () => {
      runCounterRef.current += 1;
      if (cleanupRef.current) {
        cleanupRef.current();
        cleanupRef.current = null;
      }
    };
  }, [targetIdParam, targetTypeParam, caseIdParam]);

  const handleManualRun = (e: React.FormEvent) => {
    e.preventDefault();
    const parsed = parseInt(targetInput, 10);
    if (!isNaN(parsed)) {
      launchInvestigation(parsed, 'user');
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
        <div>
          <h2 className="text-2xl font-bold tracking-tight text-slate-100">Multi-Agent Investigation Engine</h2>
          <p className="text-sm text-slate-400">
            Live LangGraph SSE investigation stream backed by deterministic ML tools and Critic groundedness verification.
          </p>
        </div>

        <form onSubmit={handleManualRun} className="flex items-center gap-2">
          <input
            type="number"
            value={targetInput}
            onChange={(e) => setTargetInput(e.target.value)}
            className="w-32 bg-slate-900 border border-slate-800 rounded-lg px-3 py-1.5 text-sm text-slate-200 focus:outline-none focus:border-emerald-500"
            placeholder="User ID"
          />
          <button
            type="submit"
            disabled={isRunning}
            className="inline-flex items-center gap-1.5 px-4 py-1.5 bg-emerald-600 hover:bg-emerald-500 disabled:opacity-50 text-slate-950 font-bold text-xs rounded-lg transition-all"
          >
            {isRunning ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Play className="w-3.5 h-3.5" />}
            <span>{isRunning ? 'Streaming SSE...' : 'Run Investigation'}</span>
          </button>
        </form>
      </div>

      {errorMsg && (
        <div className="bg-rose-950/40 border border-rose-800/60 p-3 rounded-xl text-xs text-rose-300 flex items-center gap-2">
          <AlertTriangle className="w-4 h-4 shrink-0" />
          <span>{errorMsg}</span>
        </div>
      )}

      {/* Grid: Agent Trace vs Final Case File */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Real-time Agent Reasoning Stream */}
        <div className="bg-slate-900 border border-slate-800 rounded-xl p-5 flex flex-col justify-between">
          <div>
            <div className="flex items-center justify-between mb-4">
              <h3 className="font-semibold text-slate-200 text-sm flex items-center gap-2">
                <Bot className="w-4 h-4 text-emerald-400" />
                Live Agent Trace Stream (SSE)
              </h3>
              <span className="text-[10px] font-mono text-emerald-400 bg-emerald-950/40 border border-emerald-800/40 px-2 py-0.5 rounded-full">
                {isRunning ? `Streaming (${steps.length} steps)...` : `${steps.length} Steps Completed`}
              </span>
            </div>

            <div className="space-y-3">
              {steps.length === 0 && isRunning && (
                <div className="p-6 text-center text-xs text-slate-500">Connecting to LangGraph SSE stream...</div>
              )}
              {steps.map((s, idx) => (
                <div key={idx} className="bg-slate-950 border border-slate-800/80 rounded-lg p-3 text-xs space-y-1">
                  <div className="flex items-center justify-between text-slate-400">
                    <span className="font-semibold text-emerald-400">{s.agent}</span>
                    <span className="font-mono text-[10px] text-slate-500 bg-slate-900 px-1.5 py-0.5 rounded">
                      tool: {s.tool}
                    </span>
                  </div>
                  <p className="text-slate-300 leading-relaxed">{s.action}</p>
                </div>
              ))}
            </div>
          </div>
        </div>

        {/* Synthesized Verified Case File */}
        <div className="bg-slate-900 border border-slate-800 rounded-xl p-5 flex flex-col justify-between space-y-4">
          <div>
            <div className="flex items-center justify-between mb-4">
              <h3 className="font-semibold text-slate-200 text-sm flex items-center gap-2">
                <CheckCircle2 className="w-4 h-4 text-emerald-400" />
                Verified Case Dossier {caseFile ? `(${caseFile.case_id})` : ''}
              </h3>
              {caseFile && (
                <span className="text-[10px] font-bold text-slate-950 bg-emerald-400 px-2.5 py-0.5 rounded-full">
                  Critic: {caseFile.narrative.critic_verdict} ({(caseFile.narrative.groundedness_score * 100).toFixed(1)}%)
                </span>
              )}
            </div>

            {!caseFile ? (
              <div className="p-10 text-center text-xs text-slate-500">
                {isRunning ? 'Synthesizing dossier and running Critic verification...' : 'Run an investigation to view dossier.'}
              </div>
            ) : (
              <div className="space-y-4 text-xs">
                <div>
                  <span className="text-slate-500 uppercase tracking-wider font-medium text-[10px]">Executive Summary</span>
                  <p className="text-slate-200 mt-1 leading-relaxed bg-slate-950 p-3 rounded-lg border border-slate-800 whitespace-pre-line">
                    {caseFile.narrative.summary}
                  </p>
                </div>

                <div>
                  <span className="text-slate-500 uppercase tracking-wider font-medium text-[10px]">Behavioral & Graph Analysis</span>
                  <div className="text-slate-300 mt-1 leading-relaxed bg-slate-950 p-3 rounded-lg border border-slate-800 space-y-1.5">
                    <p>{caseFile.narrative.behavior_analysis}</p>
                    <p>{caseFile.narrative.graph_collusion_analysis}</p>
                  </div>
                </div>

                <div>
                  <span className="text-slate-500 uppercase tracking-wider font-medium text-[10px]">Policy Typology Violations</span>
                  <div className="flex flex-wrap gap-2 mt-1">
                    {caseFile.narrative.policy_violations.map((v) => (
                      <span
                        key={v}
                        className="px-2.5 py-1 bg-rose-500/10 text-rose-300 border border-rose-500/30 rounded-md font-mono text-[11px]"
                      >
                        {v}
                      </span>
                    ))}
                  </div>
                </div>

                <div>
                  <span className="text-slate-500 uppercase tracking-wider font-medium text-[10px]">Evidence Citations (Audit Grounding)</span>
                  <div className="space-y-1.5 mt-1">
                    {caseFile.narrative.evidence_citations.map((c, idx) => (
                      <div key={idx} className="bg-slate-950 px-3 py-2 rounded-lg border border-slate-800 flex items-center justify-between gap-2">
                        <span className="text-slate-300">{c.claim}</span>
                        <span className="text-[10px] text-emerald-400 font-mono shrink-0">Tool: {c.tool}</span>
                      </div>
                    ))}
                  </div>
                </div>

                <div>
                  <span className="text-slate-500 uppercase tracking-wider font-medium text-[10px]">Agent Recommendation</span>
                  <div className="mt-1 flex items-center justify-between bg-slate-950 p-3 rounded-lg border border-slate-800">
                    <div>
                      <div className="font-bold text-amber-400 text-sm">
                        RECOMMENDED: {caseFile.recommended_action} (Score: {(caseFile.risk_score * 100).toFixed(1)}%)
                      </div>
                      <div className="text-[11px] text-slate-500">Autonomous restriction blocked; routed to human review queue.</div>
                    </div>
                  </div>
                </div>
              </div>
            )}
          </div>

          <div className="pt-4 border-t border-slate-800 flex justify-end">
            <Link
              to="/review-queue"
              className="inline-flex items-center gap-2 px-4 py-2 bg-emerald-600 hover:bg-emerald-500 text-slate-950 font-bold text-xs rounded-lg transition-all"
            >
              <span>Adjudicate in Human Review Queue</span>
              <ArrowRight className="w-3.5 h-3.5" />
            </Link>
          </div>
        </div>
      </div>
    </div>
  );
};
