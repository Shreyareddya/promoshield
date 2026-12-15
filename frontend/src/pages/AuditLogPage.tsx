import React from 'react';
import { useQuery } from '@tanstack/react-query';
import { api } from '../api/client';
import { FileText, Terminal, ShieldCheck } from 'lucide-react';

export const AuditLogPage: React.FC = () => {
  const { data: logs, isLoading } = useQuery({
    queryKey: ['auditLogs'],
    queryFn: api.getAuditLog,
  });

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-2xl font-bold tracking-tight text-slate-100">Audit Trail & Forensic Logs</h2>
        <p className="text-sm text-slate-400">
          Append-only cryptographic execution log of every agent invocation, tool call, parameter, and output payload.
        </p>
      </div>

      <div className="bg-slate-900 border border-slate-800 rounded-xl overflow-hidden">
        <div className="p-4 border-b border-slate-800 flex items-center justify-between">
          <div className="flex items-center gap-2">
            <Terminal className="w-4 h-4 text-emerald-400" />
            <h3 className="font-semibold text-sm text-slate-200">Execution Stream</h3>
          </div>
          <span className="text-xs text-slate-500 font-mono">Immutable Provenance Record</span>
        </div>

        {isLoading ? (
          <div className="p-8 text-center text-xs text-slate-500">Loading audit trail...</div>
        ) : (
          <div className="divide-y divide-slate-800/70">
            {logs?.map((entry) => (
              <div key={entry.id} className="p-4 text-xs space-y-2 hover:bg-slate-800/20 transition-colors">
                <div className="flex items-center justify-between">
                  <div className="flex items-center gap-2 font-mono">
                    <span className="text-emerald-400 font-bold">{entry.agent_name}</span>
                    <span className="text-slate-600">&rarr;</span>
                    <span className="text-purple-400 font-semibold">{entry.tool_called}()</span>
                  </div>
                  <span className="text-slate-500 font-mono text-[11px]">{new Date(entry.timestamp).toLocaleTimeString()}</span>
                </div>

                <div className="bg-slate-950 p-2.5 rounded-lg border border-slate-800/80 font-mono text-slate-400 text-[11px]">
                  <div><span className="text-slate-500">Params:</span> {JSON.stringify(entry.arguments)}</div>
                  <div className="mt-1"><span className="text-slate-500">Output:</span> <span className="text-slate-200">{entry.output_summary}</span></div>
                </div>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
};
