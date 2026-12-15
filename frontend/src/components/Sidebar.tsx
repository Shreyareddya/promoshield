import React from 'react';
import { NavLink } from 'react-router-dom';
import {
  LayoutDashboard,
  Binary,
  UserCheck,
  Network,
  ListOrdered,
  Bot,
  ClipboardCheck,
  Activity,
  FileText,
  ShieldCheck,
} from 'lucide-react';

const navigation = [
  { name: 'Overview', href: '/', icon: LayoutDashboard },
  { name: 'Model & Evaluation', href: '/models', icon: Binary },
  { name: 'User Risk Lookup', href: '/user-lookup', icon: UserCheck },
  { name: 'Community Explorer', href: '/communities', icon: Network },
  { name: 'Triage Queue', href: '/triage', icon: ListOrdered },
  { name: 'Agent Investigation', href: '/investigate', icon: Bot },
  { name: 'Human Review Queue', href: '/review-queue', icon: ClipboardCheck },
  { name: 'Drift & Monitoring', href: '/monitoring', icon: Activity },
  { name: 'Audit Log & Docs', href: '/audit-log', icon: FileText },
];

export const Sidebar: React.FC = () => {
  return (
    <aside className="w-64 bg-slate-900 border-r border-slate-800 flex flex-col justify-between shrink-0">
      <div>
        {/* Brand */}
        <div className="h-16 flex items-center px-6 border-b border-slate-800 gap-3">
          <div className="p-2 bg-emerald-500/10 text-emerald-400 rounded-lg border border-emerald-500/20">
            <ShieldCheck className="w-6 h-6 text-emerald-400" />
          </div>
          <div>
            <h1 className="font-bold text-slate-100 text-lg leading-tight tracking-tight">PromoShield</h1>
            <p className="text-[10px] text-slate-400 uppercase tracking-widest font-semibold">Agentic Fraud Core</p>
          </div>
        </div>

        {/* Navigation */}
        <nav className="p-4 space-y-1">
          {navigation.map((item) => {
            const Icon = item.icon;
            return (
              <NavLink
                key={item.name}
                to={item.href}
                className={({ isActive }) =>
                  `flex items-center gap-3 px-3 py-2.5 rounded-lg text-sm font-medium transition-all duration-150 ${
                    isActive
                      ? 'bg-emerald-600/10 text-emerald-400 border border-emerald-500/30'
                      : 'text-slate-400 hover:text-slate-200 hover:bg-slate-800/60'
                  }`
                }
              >
                <Icon className="w-4 h-4 shrink-0" />
                <span>{item.name}</span>
              </NavLink>
            );
          })}
        </nav>
      </div>

      {/* System Status Footer */}
      <div className="p-4 border-t border-slate-800 text-xs text-slate-500">
        <div className="flex items-center justify-between mb-1">
          <span>Backend Status</span>
          <span className="flex items-center gap-1.5 text-emerald-400 font-medium">
            <span className="w-2 h-2 rounded-full bg-emerald-400 animate-pulse"></span>
            Online
          </span>
        </div>
        <div className="text-[11px] text-slate-400">Model: Stacking-GNN-v2.0</div>
      </div>
    </aside>
  );
};
