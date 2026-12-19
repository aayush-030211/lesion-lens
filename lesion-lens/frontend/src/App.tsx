// Main App component with state machine

import React, { useState, useCallback, useEffect } from 'react';
import { ThreeBackground } from './components/ThreeBackground';
import { DiagnosticsHero } from './components/DiagnosticsHero';
import { DropzoneCard } from './components/DropzoneCard';
import { AnalyzeButton } from './components/AnalyzeButton';
import { ScanLoader } from './components/ScanLoader';
import { ResultsPanel } from './components/ResultsPanel';
import { DisclaimerBanner } from './components/DisclaimerBanner';
import { api, PredictResponse, ApiError } from './api';
import type { AppState, AppError } from './types';
import { useReducedMotion } from './hooks/useReducedMotion';

function App() {
  const reducedMotion = useReducedMotion();
  const [state, setState] = useState<AppState>('idle');
  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [response, setResponse] = useState<PredictResponse | null>(null);
  const [error, setError] = useState<AppError | null>(null);
  const [caseSeed, setCaseSeed] = useState<number | null>(null);

  // Cleanup preview on unmount
  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
    };
  }, [previewUrl]);

  const handleFileSelect = useCallback((selectedFile: File) => {
    setFile(selectedFile);
    const url = URL.createObjectURL(selectedFile);
    setPreviewUrl(url);
    setState('ready');
    setError(null);
    setResponse(null);
  }, []);

  const handleAnalyze = useCallback(async () => {
    if (!file) return;
    
    setState('scanning');
    setError(null);

    try {
      const result = await api.predict(file, { explain: true, topk: 3 });
      setResponse(result);
      setState('results');
    } catch (err) {
      if (err instanceof ApiError) {
        setError({ code: err.code, message: err.message, request_id: err.requestId });
      } else {
        setError({ code: 'unknown', message: 'An unexpected error occurred', request_id: '' });
      }
      setState('error');
    }
  }, [file]);

  const handleRetry = useCallback(() => {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setFile(null);
    setPreviewUrl(null);
    setResponse(null);
    setError(null);
    setState('idle');
  }, [previewUrl]);

  const handleErrorRetry = useCallback(() => {
    setState(file ? 'ready' : 'idle');
    setError(null);
  }, [file]);

  return (
    <div className="min-h-screen flex flex-col">
      {/* Ambient background */}
      <ThreeBackground seed={caseSeed || 0} />

      {/* Main content */}
      <main className="flex-1 flex flex-col items-center justify-center px-4 py-12 relative z-10">
        <div className="w-full max-w-4xl">
          {/* Header */}
          <header className="mb-8 text-center animate-fade-in">
            <h1 className="text-3xl md:text-4xl font-light tracking-tight text-text mb-2">
              Lesion Lens
            </h1>
            <p className="text-muted text-sm max-w-xl mx-auto">
              Educational dermoscopy classifier with Grad-CAM explanations.
              <span className="font-mono"> Not a medical device.</span>
            </p>
          </header>

          {/* State machine content */}
          <div className="space-y-6">
            {state === 'idle' && (
              <>
                <DiagnosticsHero />
                <DropzoneCard
                  onFileSelect={handleFileSelect}
                  state="idle"
                  disabled={false}
                />
              </>
            )}

            {state === 'ready' && (
              <>
                <DropzoneCard
                  onFileSelect={handleFileSelect}
                  state="file-selected"
                  disabled={false}
                />
                <div className="flex justify-center">
                  <AnalyzeButton onClick={handleAnalyze} disabled={false} loading={false} />
                </div>
              </>
            )}

            {state === 'scanning' && (
              <ScanLoader />
            )}

            {state === 'results' && response && previewUrl && (
              <ResultsPanel
                response={response}
                originalPreview={previewUrl}
                onRetry={handleRetry}
              />
            )}

            {state === 'error' && error && (
              <div className="glass rounded-2xl p-8 text-center animate-fade-in" role="alert">
                <div className="glass rounded-full p-3 w-12 h-12 mx-auto mb-4 flex items-center justify-center border border-error/30">
                  <svg className="w-6 h-6 text-error" fill="none" stroke="currentColor" viewBox="0 0 24 24" strokeWidth="2">
                    <path strokeLinecap="round" strokeLinejoin="round" d="M12 9v3.75m9-.75a9 9 0 11-18 0 9 9 0 0118 0zm-9 3.75h.008v.008H12v-.008z" />
                  </svg>
                </div>
                <h2 className="text-xl font-medium text-text mb-2">Analysis Failed</h2>
                <p className="text-muted mb-4 max-w-md mx-auto">{error.message}</p>
                <div className="flex flex-col sm:flex-row gap-3 justify-center">
                  <button
                    onClick={handleErrorRetry}
                    className="glass px-6 py-3 rounded-lg font-mono border border-hairline hover:border-primary/50 transition-colors"
                  >
                    Try Again
                  </button>
                  <button
                    onClick={handleRetry}
                    className="glass px-6 py-3 rounded-lg font-mono text-muted hover:text-text transition-colors"
                  >
                    New Image
                  </button>
                </div>
                {error.request_id && (
                  <p className="mt-4 text-xs text-muted/60 font-mono">
                    Request ID: {error.request_id} · Code: {error.code}
                  </p>
                )}
              </div>
            )}
          </div>
        </div>
      </main>

      {/* Disclaimer banner (always visible) */}
      <DisclaimerBanner />

      {/* Reduced motion class on html */}
      <script
        dangerouslySetInnerHTML={{
          __html: `
            (function() {
              const mediaQuery = window.matchMedia('(prefers-reduced-motion: reduce)');
              if (mediaQuery.matches) document.documentElement.classList.add('reduced-motion');
              mediaQuery.addEventListener('change', e => {
                document.documentElement.classList.toggle('reduced-motion', e.matches);
              });
            })();
          `,
        }}
      />
    </div>
  );
}

export default App;