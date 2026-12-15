import React, { useEffect, useRef, useState } from 'react';
import { useSearchParams } from 'react-router-dom';
import { useQuery } from '@tanstack/react-query';
import { api } from '../api/client';
import cytoscape from 'cytoscape';
import { Network, Info, ShieldAlert, Users } from 'lucide-react';
import { useTheme } from '../theme/ThemeContext';

export const CommunityExplorerPage: React.FC = () => {
  const { palette } = useTheme();
  const [searchParams, setSearchParams] = useSearchParams();
  const initialCommId = searchParams.get('id') || '3257614';
  const [commIdInput, setCommIdInput] = useState(initialCommId);
  const [activeCommId, setActiveCommId] = useState(Number(initialCommId) || 3257614);
  const [selectedNode, setSelectedNode] = useState<any>(null);

  const containerRef = useRef<HTMLDivElement>(null);
  const cyRef = useRef<cytoscape.Core | null>(null);

  const { data: report, isLoading: loadingReport } = useQuery({
    queryKey: ['communityReport', activeCommId],
    queryFn: () => api.getCommunityReport(activeCommId),
  });

  const { data: graphData, isLoading: loadingGraph } = useQuery({
    queryKey: ['communityGraph', activeCommId],
    queryFn: () => api.getCommunityGraph(activeCommId),
  });

  const handleSearch = (e: React.FormEvent) => {
    e.preventDefault();
    const parsed = parseInt(commIdInput, 10);
    if (!isNaN(parsed)) {
      setActiveCommId(parsed);
      setSearchParams({ id: parsed.toString() });
    }
  };

  useEffect(() => {
    if (!containerRef.current || !graphData) return;

    if (cyRef.current) {
      cyRef.current.destroy();
    }

    const elements = [
      ...graphData.nodes.map((n) => ({
        data: {
          id: n.id,
          label: n.label,
          degree: n.degree,
          is_fraud: n.is_fraud,
          risk_score: n.risk_score,
        },
      })),
      ...graphData.edges.map((e) => ({
        data: {
          id: e.id,
          source: e.source,
          target: e.target,
          weight: e.weight,
        },
      })),
    ];

    const cy = cytoscape({
      container: containerRef.current,
      elements,
      style: [
        {
          selector: 'node',
          style: {
            label: 'data(label)',
            'font-size': '10px',
            color: palette.chartTooltipText,
            'text-valign': 'bottom',
            'text-margin-y': 4,
            'background-color': (ele: any) => (ele.data('is_fraud') ? palette.cyFraud : palette.cyNormal),
            width: (ele: any) => Math.max(16, Math.min(36, ele.data('degree') * 3)),
            height: (ele: any) => Math.max(16, Math.min(36, ele.data('degree') * 3)),
            'border-width': 2,
            'border-color': palette.chartTooltipBg,
          },
        },
        {
          selector: 'edge',
          style: {
            width: (ele: any) => Math.max(1, Math.min(6, ele.data('weight'))),
            'line-color': palette.cyEdge,
            'curve-style': 'bezier',
            opacity: 0.65,
          },
        },
        {
          selector: 'node:selected',
          style: {
            'border-color': palette.cySelectedBorder,
            'border-width': 4,
          },
        },
      ],
      layout: {
        name: 'cose',
        animate: false,
      },
    });

    cy.on('tap', 'node', (evt) => {
      setSelectedNode(evt.target.data());
    });

    cy.on('tap', (evt) => {
      if (evt.target === cy) {
        setSelectedNode(null);
      }
    });

    cyRef.current = cy;

    return () => {
      cy.destroy();
    };
  }, [graphData, palette]);

  return (
    <div className="space-y-6">
      {/* Page Header */}
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
        <div>
          <h2 className="text-2xl font-bold tracking-tight text-slate-100">Community Graph Explorer</h2>
          <p className="text-sm text-slate-400">
            Interactive topological visualization of Louvain clusters, multi-relation sharing, and collusion rings.
          </p>
        </div>

        <form onSubmit={handleSearch} className="flex items-center gap-2">
          <input
            type="number"
            value={commIdInput}
            onChange={(e) => setCommIdInput(e.target.value)}
            className="w-40 bg-slate-900 border border-slate-800 rounded-lg px-3 py-1.5 text-sm text-slate-200 focus:outline-none focus:border-purple-500"
            placeholder="Community ID"
          />
          <button
            type="submit"
            className="px-4 py-1.5 bg-purple-600 hover:bg-purple-500 text-white font-semibold text-xs rounded-lg transition-all"
          >
            Render Subgraph
          </button>
        </form>
      </div>

      {/* Community KPI Bar */}
      <div className="grid grid-cols-1 sm:grid-cols-4 gap-4">
        <div className="bg-slate-900 border border-slate-800 rounded-xl p-4">
          <span className="text-xs text-slate-500">Community Size</span>
          <div className="text-xl font-bold text-slate-200 mt-1">{report?.size ?? '--'} users</div>
        </div>

        <div className="bg-slate-900 border border-slate-800 rounded-xl p-4">
          <span className="text-xs text-slate-500">Train Fraud Prior</span>
          <div className="text-xl font-bold text-rose-400 mt-1">
            {report ? `${(report.train_fraud_rate * 100).toFixed(1)}%` : '--'}
          </div>
        </div>

        <div className="bg-slate-900 border border-slate-800 rounded-xl p-4">
          <span className="text-xs text-slate-500">Cluster Density</span>
          <div className="text-xl font-bold text-cyan-400 mt-1">{report?.density.toFixed(2) ?? '--'}</div>
        </div>

        <div className="bg-slate-900 border border-slate-800 rounded-xl p-4">
          <span className="text-xs text-slate-500">Primary Hub Node</span>
          <div className="text-xl font-bold text-purple-400 mt-1">User #{report?.hub_nodes[0] ?? '--'}</div>
        </div>
      </div>

      {/* Interactive Cytoscape Canvas */}
      <div className="grid grid-cols-1 lg:grid-cols-4 gap-6">
        <div className="lg:col-span-3 bg-slate-950 border border-slate-800 rounded-xl overflow-hidden relative">
          <div className="absolute top-3 left-3 z-10 bg-slate-900/80 backdrop-blur-sm border border-slate-800 px-3 py-1.5 rounded-lg text-xs text-slate-400 flex items-center gap-3">
            <span className="flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 rounded-full bg-rose-500"></span> Confirmed Fraud
            </span>
            <span className="flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 rounded-full bg-emerald-500"></span> Normal / Unlabeled
            </span>
            <span>Size = Degree</span>
          </div>

          <div ref={containerRef} className="w-full h-[450px]" />
        </div>

        {/* Node Inspector Sidebar */}
        <div className="bg-slate-900 border border-slate-800 rounded-xl p-5 flex flex-col justify-between">
          <div>
            <h3 className="font-semibold text-sm text-slate-200 mb-3 flex items-center gap-2">
              <Info className="w-4 h-4 text-purple-400" />
              Node Inspector
            </h3>

            {selectedNode ? (
              <div className="space-y-3 text-xs">
                <div>
                  <span className="text-slate-500">Identifier:</span>
                  <p className="font-semibold text-slate-200 text-sm">{selectedNode.label}</p>
                </div>
                <div>
                  <span className="text-slate-500">Degree (Connections):</span>
                  <p className="font-semibold text-slate-200">{selectedNode.degree}</p>
                </div>
                <div>
                  <span className="text-slate-500">Fraud Flag:</span>
                  <p className="font-semibold text-rose-400">{selectedNode.is_fraud ? 'Confirmed Fraud' : 'Normal / Unlabeled'}</p>
                </div>
                {selectedNode.risk_score && (
                  <div>
                    <span className="text-slate-500">Calibrated Risk:</span>
                    <p className="font-bold text-amber-400">{(selectedNode.risk_score * 100).toFixed(1)}%</p>
                  </div>
                )}
              </div>
            ) : (
              <p className="text-xs text-slate-500 py-8 text-center leading-relaxed">
                Click on any node in the graph canvas to inspect its degree, risk score, and relation attributes.
              </p>
            )}
          </div>

          {selectedNode && (
            <div className="pt-4 border-t border-slate-800">
              <a
                href={`/user-lookup?id=${String(selectedNode.id).replace(/^u_\d+_/, '')}`}
                className="block text-center w-full py-1.5 bg-slate-800 hover:bg-slate-700 text-slate-200 text-xs rounded-lg font-medium transition-all"
              >
                Inspect User Profile
              </a>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
