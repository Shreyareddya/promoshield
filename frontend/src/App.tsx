import React from 'react';
import { BrowserRouter, Routes, Route, Navigate } from 'react-router-dom';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { Sidebar } from './components/Sidebar';
import { Header } from './components/Header';
import { OverviewPage } from './pages/OverviewPage';
import { ModelEvalPage } from './pages/ModelEvalPage';
import { UserLookupPage } from './pages/UserLookupPage';
import { CommunityExplorerPage } from './pages/CommunityExplorerPage';
import { TriagePage } from './pages/TriagePage';
import { InvestigationPage } from './pages/InvestigationPage';
import { ReviewQueuePage } from './pages/ReviewQueuePage';
import { MonitoringPage } from './pages/MonitoringPage';
import { AuditLogPage } from './pages/AuditLogPage';

const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      refetchOnWindowFocus: false,
      staleTime: 1000 * 60 * 5, // 5 minutes
    },
  },
});

export const App: React.FC = () => {
  return (
    <QueryClientProvider client={queryClient}>
      <BrowserRouter>
        <div className="flex h-screen w-screen overflow-hidden bg-slate-950 text-slate-100">
          {/* Main Navigation Sidebar */}
          <Sidebar />

          {/* Core Content Area */}
          <div className="flex-1 flex flex-col min-w-0 overflow-hidden">
            <Header />

            <main className="flex-1 overflow-y-auto p-6 md:p-8">
              <div className="max-w-7xl mx-auto">
                <Routes>
                  <Route path="/" element={<OverviewPage />} />
                  <Route path="/models" element={<ModelEvalPage />} />
                  <Route path="/user-lookup" element={<UserLookupPage />} />
                  <Route path="/communities" element={<CommunityExplorerPage />} />
                  <Route path="/triage" element={<TriagePage />} />
                  <Route path="/investigate" element={<InvestigationPage />} />
                  <Route path="/review-queue" element={<ReviewQueuePage />} />
                  <Route path="/monitoring" element={<MonitoringPage />} />
                  <Route path="/audit-log" element={<AuditLogPage />} />
                  <Route path="*" element={<Navigate to="/" replace />} />
                </Routes>
              </div>
            </main>
          </div>
        </div>
      </BrowserRouter>
    </QueryClientProvider>
  );
};

export default App;
