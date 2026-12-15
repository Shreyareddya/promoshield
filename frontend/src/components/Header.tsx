import React, { useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { Search, ShieldAlert, BadgeInfo, Palette } from 'lucide-react';
import { THEMES, type ThemeId, useTheme } from '../theme/ThemeContext';

export const Header: React.FC = () => {
  const [searchId, setSearchId] = useState('');
  const navigate = useNavigate();
  const { theme, setTheme } = useTheme();

  const handleSearch = (e: React.FormEvent) => {
    e.preventDefault();
    if (searchId.trim()) {
      navigate(`/user-lookup?id=${encodeURIComponent(searchId.trim())}`);
    }
  };

  return (
    <header className="h-16 border-b border-slate-800 bg-slate-900/60 backdrop-blur-sm px-6 flex items-center justify-between gap-4 sticky top-0 z-30">
      {/* Global Search */}
      <form onSubmit={handleSearch} className="flex-1 min-w-[200px] max-w-md relative">
        <Search className="w-4 h-4 text-slate-500 absolute left-3 top-1/2 -translate-y-1/2" />
        <input
          type="text"
          placeholder="Lookup user by ID (e.g. 10542 or 2)..."
          value={searchId}
          onChange={(e) => setSearchId(e.target.value)}
          className="w-full bg-slate-950 border border-slate-800 rounded-lg pl-9 pr-4 py-2 text-sm text-slate-200 placeholder-slate-500 focus:outline-none focus:border-emerald-500 focus:ring-1 focus:ring-emerald-500 transition-all"
        />
      </form>

      {/* Theme Selector & Status Badges */}
      <div className="flex items-center gap-3 shrink-0">
        <div
          role="group"
          aria-label="Dashboard Theme Selector"
          className="flex items-center gap-1 bg-slate-950 border border-slate-800 rounded-full p-1"
        >
          <span className="hidden md:flex items-center gap-1 pl-2 pr-1 text-[11px] text-slate-400 font-medium">
            <Palette className="w-3.5 h-3.5 text-amber-400" />
            <span>Theme</span>
          </span>
          {(['midnight-teal', 'ink-navy', 'smokey-gray'] as ThemeId[]).map((tid) => {
            const meta = THEMES[tid];
            const active = theme === tid;
            return (
              <button
                key={tid}
                type="button"
                data-testid={`theme-option-${tid}`}
                aria-pressed={active}
                title={meta.description}
                onClick={() => setTheme(tid)}
                className={`flex items-center gap-1.5 px-2.5 py-1 rounded-full text-[11px] font-semibold transition-all ${
                  active
                    ? 'bg-emerald-500/20 text-emerald-400 border border-emerald-500/30 shadow-sm'
                    : 'text-slate-400 hover:text-slate-200 border border-transparent'
                }`}
              >
                <span className="flex items-center -space-x-1">
                  {meta.swatches.map((hex, i) => (
                    <span
                      key={i}
                      className="w-2.5 h-2.5 rounded-full border border-slate-900"
                      style={{ backgroundColor: hex }}
                    />
                  ))}
                </span>
                <span>{meta.shortName}</span>
              </button>
            );
          })}
        </div>

        <div className="hidden 2xl:flex items-center gap-2 bg-slate-800/80 border border-slate-700/60 rounded-full px-3 py-1 text-xs text-slate-300">
          <BadgeInfo className="w-3.5 h-3.5 text-cyan-400" />
          <span>Evaluation Mode: Ground-truth Blinded</span>
        </div>

        <div className="hidden lg:flex items-center gap-2 bg-emerald-950/40 border border-emerald-800/50 rounded-full px-3 py-1 text-xs text-emerald-400 font-medium">
          <ShieldAlert className="w-3.5 h-3.5" />
          <span>Stacking-GNN v2.0 (Live)</span>
        </div>
      </div>
    </header>
  );
};
