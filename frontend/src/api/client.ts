/**
 * PromoShield API Client.
 * Connects to the live FastAPI backend (VITE_USE_MOCKS=false).
 */

import type {
  HealthResponse,
  ModelInfoResponse,
  UserProfileResponse,
  UserScoreResponse,
  UserExplanationResponse,
  CommunityReportResponse,
  CommunityGraphResponse,
  TriageResponse,
  CaseFileResponse,
  ReviewQueueItem,
  ReviewDecisionRequest,
  MonitoringDriftResponse,
  EvaluationSummaryResponse,
  AuditLogItem,
} from './types';

export const API_BASE = import.meta.env.VITE_API_BASE || '/api';
export const USE_MOCKS = import.meta.env.VITE_USE_MOCKS === 'true';

async function fetchJson<T>(url: string, options?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${url}`, {
    headers: {
      'Content-Type': 'application/json',
      ...(options?.headers || {}),
    },
    ...options,
  });

  if (!res.ok) {
    throw new Error(`API Error ${res.status}: ${res.statusText}`);
  }

  return res.json();
}

export interface AgentStreamStep {
  agent: string;
  tool: string;
  status: string;
  action: string;
}

export const api = {
  getHealth: () => fetchJson<HealthResponse>('/health'),
  getModelInfo: () => fetchJson<ModelInfoResponse>('/model/info'),
  getUserProfile: (id: number) => fetchJson<UserProfileResponse>(`/users/${id}`),
  getUserScore: (id: number) => fetchJson<UserScoreResponse>(`/users/${id}/score`),
  getUserExplanation: (id: number) => fetchJson<UserExplanationResponse>(`/users/${id}/explanation`),
  getCommunityReport: (id: number) => fetchJson<CommunityReportResponse>(`/communities/${id}`),
  getCommunityGraph: (id: number) => fetchJson<CommunityGraphResponse>(`/communities/${id}/graph`),
  getTriage: (top_n: number = 50) => fetchJson<TriageResponse>(`/triage?top_n=${top_n}`),
  investigate: (target_type: 'user' | 'community', target_id: number) =>
    fetchJson<{ case_id: string; target_id: number; status: string; stream_url: string }>('/investigate', {
      method: 'POST',
      body: JSON.stringify({ target_type, target_id }),
    }),
  streamInvestigation: (
    streamUrl: string,
    handlers: {
      onStep: (step: AgentStreamStep) => void;
      onComplete: (caseFile: CaseFileResponse) => void;
      onError: (err: string) => void;
    }
  ): (() => void) => {
    const normalized = streamUrl.startsWith('/api') ? streamUrl : `${API_BASE}${streamUrl}`;
    const es = new EventSource(normalized);
    let completed = false;

    es.addEventListener('step', (evt: MessageEvent) => {
      try {
        const parsed = JSON.parse(evt.data) as AgentStreamStep;
        handlers.onStep(parsed);
      } catch (e: any) {
        handlers.onError(e?.message || 'Failed to parse SSE step');
      }
    });

    es.addEventListener('complete', (evt: MessageEvent) => {
      completed = true;
      try {
        const parsed = JSON.parse(evt.data) as CaseFileResponse;
        handlers.onComplete(parsed);
      } catch (e: any) {
        handlers.onError(e?.message || 'Failed to parse SSE completion payload');
      } finally {
        es.close();
      }
    });

    es.onerror = () => {
      if (!completed) {
        handlers.onError('SSE connection closed before completion');
      }
      es.close();
    };

    return () => es.close();
  },
  getCaseFile: (case_id: string) => fetchJson<CaseFileResponse>(`/cases/${case_id}`),
  getReviewQueue: () => fetchJson<ReviewQueueItem[]>('/review-queue'),
  submitReviewDecision: (id: string, payload: ReviewDecisionRequest) =>
    fetchJson<{ queue_id: string; status: string }>(`/review-queue/${id}/decision`, {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  getMonitoringDrift: (refresh: boolean = false) =>
    fetchJson<MonitoringDriftResponse>(`/monitoring/drift${refresh ? '?refresh=true' : ''}`),
  getEvaluationSummary: () => fetchJson<EvaluationSummaryResponse>('/evaluation/summary'),
  getAuditLog: () => fetchJson<AuditLogItem[]>('/audit-log'),
};
